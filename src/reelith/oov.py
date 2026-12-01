"""Out-of-vocabulary resolution: sidecar match, else TMDB-proxy imputation.

Two outcomes, both explicit — an in-vocabulary row, or a session-only synthetic
vector from 3-5 proxy films. Anything else raises `MissingAnchor` with a reason
the BYO LLM can act on (parametric-memory bypass).
"""

from __future__ import annotations

import difflib
import json
import os
from dataclasses import dataclass, field

from reelith.artifact import normalize_title

TMDB_BASE = "https://api.themoviedb.org/3"
CACHE_TTL_DAYS = 90
MIN_PROXIES = 3
MAX_PROXIES = 5
FUZZY_THRESHOLD = 0.9


class MissingAnchorError(RuntimeError):
    """No row and no imputable proxies; carries a machine-readable reason."""

    def __init__(self, title: str, reason: str, detail: str = "") -> None:
        self.title = title
        self.reason = reason
        self.detail = detail
        super().__init__(f"cannot anchor {title!r}: {reason}" + (f" ({detail})" if detail else ""))


@dataclass(frozen=True)
class ResolvedAnchor:
    title: str
    row: int | None = None
    synthetic: list[float] | None = None
    provenance: list[int] = field(default_factory=list)

    @property
    def is_synthetic(self) -> bool:
        return self.synthetic is not None

    def to_dict(self) -> dict:
        out: dict = {"title": self.title, "synthetic": self.is_synthetic}
        if self.row is not None:
            out["row"] = self.row
        if self.provenance:
            out["provenance"] = self.provenance
        return out


@dataclass(frozen=True)
class FilmMeta:
    title: str
    year: int | None
    director: str | None
    genres: tuple[str, ...]
    cast: tuple[str, ...]

    @property
    def decade(self) -> int | None:
        return (self.year // 10) * 10 if self.year else None


class TmdbClient:
    """Thin TMDB wrapper: search + credits, cached, rate-limited, key from env."""

    def __init__(self, state=None, api_key: str | None = None, transport=None, rate: float = 0.34):
        self._state = state
        self._key = api_key if api_key is not None else os.environ.get("TMDB_API_KEY")
        self._transport = transport
        self._positives = int(max(0.0, rate) * 1000)
        self._last = 0.0
        self.http_calls = 0

    @property
    def has_key(self) -> bool:
        return bool(self._key)

    def _cache_get(self, key: str) -> dict | None:
        if self._state is None:
            return None
        raw = self._state.tmdb_cache_get(key, CACHE_TTL_DAYS)
        return json.loads(raw) if raw else None

    def _cache_put(self, key: str, payload: dict) -> None:
        """Persist one payload; serialization happens here, in exactly one place."""
        if self._state is not None:
            self._state.tmdb_cache_put(key, json.dumps(payload))

    @staticmethod
    def cache_key(path: str, params: dict) -> str:
        """Stable cache key for one request; shared by reads and writes."""
        return path + "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))

    def _get(self, path: str, params: dict) -> dict | None:
        import httpx  # local import keeps the module importable without httpx

        cache_key = self.cache_key(path, params)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached
        if not self.has_key:
            return None
        import time

        delay = self._positives / 1000.0 - (time.monotonic() - self._last)
        if delay > 0:
            time.sleep(delay)
        self._last = time.monotonic()
        self.http_calls += 1
        with httpx.Client(transport=self._transport, timeout=15.0) as client:
            resp = client.get(f"{TMDB_BASE}{path}", params={**params, "api_key": self._key})
            if resp.status_code == 404:
                return None
            resp.raise_for_status()
            payload = resp.json()
        self._cache_put(cache_key, payload)
        return payload

    def search_movie(self, title: str, year: int | None) -> dict | None:
        params = {"query": title, "include_adult": "false"}
        if year:
            params["year"] = str(year)
        payload = self._get("/search/movie", params)
        if not payload:
            return None
        results = payload.get("results") or []
        return results[0] if results else None

    def credits(self, movie_id: int) -> dict | None:
        return self._get(f"/movie/{movie_id}/credits", {})

    def lookup(self, title: str, year: int | None) -> FilmMeta | None:
        """Search a title and assemble the metadata proxy scoring needs."""
        if not self.has_key:
            raise MissingAnchorError(title, "no_api_key")
        hit = self.search_movie(title, year)
        if not hit:
            return None
        movie_id = hit.get("id")
        genres = tuple(g.get("name", "") for g in (hit.get("genres") or []) if g.get("name"))
        director = None
        cast: tuple[str, ...] = ()
        if movie_id is not None:
            credits = self.credits(movie_id) or {}
            director = next(
                (c.get("name") for c in credits.get("crew", []) if c.get("job") == "Director"),
                None,
            )
            cast = tuple(c.get("name", "") for c in (credits.get("cast") or [])[:3])
        release = hit.get("release_date") or ""
        hit_year = int(release[:4]) if release[:4].isdigit() else year
        return FilmMeta(
            title=hit.get("title") or title,
            year=hit_year,
            director=director,
            genres=genres,
            cast=cast,
        )


def proxy_score(candidate, meta: FilmMeta) -> float:
    """2·director + genre overlap + 0.75·cast overlap + 0.5·decade."""
    score = 0.0
    if meta.director and candidate.director:
        if meta.director.casefold() in candidate.director.casefold():
            score += 2.0
    cand_genres = {g.casefold() for g in candidate.genres}
    if cand_genres and meta.genres:
        score += len(cand_genres & {g.casefold() for g in meta.genres})
    if meta.cast:
        joined = " ".join(candidate.themes + candidate.genres).casefold()
        # The sidecar has no cast column; themes are the only text proxy available.
        score += 0.75 * sum(1 for actor in meta.cast if actor.casefold() in joined)
    if meta.decade and candidate.year and (candidate.year // 10) * 10 == meta.decade:
        score += 0.5
    return score


class Resolver:
    """Sidecar lookup, then TMDB-proxy imputation; session-only synthetic cache."""

    def __init__(
        self,
        artifact,
        engine,
        tmdb: TmdbClient | None = None,
        letterboxd=None,
    ) -> None:
        self._artifact = artifact
        self._engine = engine
        self._tmdb = tmdb
        self._letterboxd = letterboxd
        self._session: dict[str, ResolvedAnchor] = {}

    def resolve(self, title: str, year: int | None = None) -> ResolvedAnchor:
        if not title or not title.strip():
            raise MissingAnchorError(title, "bad_title")
        key = f"{normalize_title(title)}|{year or ''}"
        if key in self._session:
            return self._session[key]

        row = self._sidecar_lookup(title, year)
        if row is not None:
            hit = ResolvedAnchor(title=title, row=row)
            self._session[key] = hit
            return hit

        # Live platform data first: real films the index knows, no API key.
        proxies = self._letterboxd_proxies(title, year)
        if not proxies:
            proxies = self._find_proxies(self._tmdb_meta(title, year))
        if not proxies:
            raise MissingAnchorError(title, "no_proxy")

        synthetic = list(self._engine.impute(proxies))
        resolved = ResolvedAnchor(
            title=title,
            synthetic=synthetic,
            provenance=[self._artifact.films[r].film_id for r in proxies],
        )
        self._session[key] = resolved
        return resolved

    def _letterboxd_proxies(self, title: str, year: int | None) -> list[int]:
        """Rows of a missing film's Letterboxd "similar films" that we index."""
        if self._letterboxd is None:
            return []
        try:
            slugs = self._letterboxd.similar_for_title(title, year)
        except Exception:
            # Network failure must degrade to the TMDB path, not kill the query.
            return []
        rows: list[int] = []
        for slug in slugs:
            film = self._artifact.by_slug(slug)
            if film is not None:
                rows.append(film.row)
        return rows[:MAX_PROXIES]

    def _sidecar_lookup(self, title: str, year: int | None) -> int | None:
        film = self._artifact.by_title(title, year)
        if film is not None:
            return film.row
        # Fuzzy fallback at >= 0.9 against known titles.
        target = normalize_title(title)
        best_score = 0.0
        best = None
        for f in self._artifact.films:
            score = difflib.SequenceMatcher(None, target, normalize_title(f.title)).ratio()
            if score > best_score:
                best_score, best = score, f
        if best is not None and best_score >= FUZZY_THRESHOLD:
            return best.row
        return None

    def _tmdb_meta(self, title: str, year: int | None) -> FilmMeta:
        if self._tmdb is None or not self._tmdb.has_key:
            raise MissingAnchorError(title, "no_api_key")
        try:
            meta = self._tmdb.lookup(title, year)
        except MissingAnchorError:
            raise
        except Exception as e:  # network/API failure
            raise MissingAnchorError(title, "network", str(e)) from e
        if meta is None:
            raise MissingAnchorError(title, "no_tmdb_result")
        return meta

    def _find_proxies(self, meta: FilmMeta) -> list[int]:
        scored = []
        for f in self._artifact.films:
            s = proxy_score(f, meta)
            if s > 0:
                scored.append((s, f.row))
        scored.sort(key=lambda x: (-x[0], x[1]))
        picked = [row for _, row in scored[:MAX_PROXIES]]
        if len(picked) >= MIN_PROXIES:
            return picked

        # Relaxed retry: genres + decade only.
        relaxed = []
        for f in self._artifact.films:
            s = 0.0
            if meta.genres and {g.casefold() for g in f.genres} & {
                g.casefold() for g in meta.genres
            }:
                s += 1.0
            if meta.decade and f.year and (f.year // 10) * 10 == meta.decade:
                s += 0.5
            if s > 0:
                relaxed.append((s, f.row))
        relaxed.sort(key=lambda x: (-x[0], x[1]))
        picked = [row for _, row in relaxed[:MAX_PROXIES]]
        return picked if len(picked) >= MIN_PROXIES else []
