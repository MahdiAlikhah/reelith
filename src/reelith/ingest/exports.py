"""Parse IMDb CSV and Trakt (.zip / .json / .csv) exports into normalized state rows.

Uses only the stdlib; dispatches Letterboxd, IMDb, and Trakt exports from one path entry point.
"""

from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from pathlib import Path

from reelith.ingest.archive import (
    DIARY_NAME,
    LIKES_NAME,
    RATINGS_NAME,
    WATCHED_NAME,
    WATCHLIST_NAME,
    IngestError,
    ingest_from_zip,
)
from reelith.ingest.models import (
    IngestResult,
    RawEntry,
    parse_rating_10,
    parse_year,
    resolve_film,
    resolve_slugs,
    slug_from_name,
    to_watch_events,
    to_watchlist_items,
)
from reelith.state import IngestCounts

LETTERBOXD_MEMBERS = {DIARY_NAME, RATINGS_NAME, WATCHED_NAME, LIKES_NAME, WATCHLIST_NAME}
IMDB_FILM_TYPES = {
    "movie",
    "film",
    "feature film",
    "short",
    "tv movie",
    "tvmovie",
    "tv short",
    "tvshort",
    "video",
}
TRAKT_CSV_HINTS = {
    "trakt_id",
    "imdb_id",
    "tmdb_id",
    "imdb",
    "tmdb",
    "watched_at",
    "rated_at",
    "listed_at",
}
ISO_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")


def _decode_text(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _iso_date(value: object) -> str | None:
    if value is None:
        return None
    m = ISO_DATE_RE.match(str(value).strip())
    return m.group(1) if m else None


def _parse_int(value: object) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _clean_imdb(value: object) -> str | None:
    text = str(value or "").strip().lower()
    return text if text.startswith("tt") else None


def _canonicalize(entries: list[RawEntry], artifact) -> list[RawEntry]:
    """Rewrite entry slugs to the artifact's canonical slug when resolved by ID/title."""
    out: list[RawEntry] = []
    for e in entries:
        film = resolve_film(e, artifact)
        slug = getattr(film, "slug", None) or e.slug
        out.append(
            e
            if slug == e.slug
            else RawEntry(
                slug=slug,
                title=e.title,
                year=e.year,
                rating=e.rating,
                watched_date=e.watched_date,
                liked=e.liked,
                imdb_id=e.imdb_id,
                tmdb_id=e.tmdb_id,
            )
        )
    return out


def _dedupe_watches(entries: list[RawEntry]) -> list[RawEntry]:
    """Collapse duplicate (slug, watched_date) rows, keeping rating/title/year."""
    deduped: dict[tuple[str, str | None], RawEntry] = {}
    for e in entries:
        key = (e.slug, e.watched_date)
        prev = deduped.get(key)
        if prev is None:
            deduped[key] = e
        else:
            deduped[key] = RawEntry(
                slug=prev.slug,
                title=prev.title or e.title,
                year=prev.year or e.year,
                rating=prev.rating if prev.rating is not None else e.rating,
                watched_date=prev.watched_date,
                liked=prev.liked or e.liked,
                imdb_id=prev.imdb_id or e.imdb_id,
                tmdb_id=prev.tmdb_id if prev.tmdb_id is not None else e.tmdb_id,
            )
    return list(deduped.values())


# -- IMDb CSV ----------------------------------------------------------------
def ingest_from_imdb(
    csv_path: str | Path,
    *,
    state,
    artifact,
    watchlist: bool | None = None,
) -> IngestResult:
    """Ingest an IMDb Ratings CSV or Watchlist/List CSV.

    Auto-detects ratings vs. watchlist by the presence of `Your Rating` unless
    `watchlist` is explicitly set. Non-film rows (TV series, episodes, games)
    are skipped so they do not pollute watch history or unresolved counts.
    """
    path = Path(csv_path)
    if not path.exists():
        raise IngestError(f"IMDb CSV not found: {path}")

    reader = csv.DictReader(io.StringIO(_decode_text(path.read_bytes())))
    fields = set(reader.fieldnames or ())
    missing = {"Const", "Title"} - fields
    if missing:
        raise IngestError(
            f"{path.name} is missing IMDb column(s) {sorted(missing)}; got {sorted(fields)}"
        )

    is_watchlist = ("Your Rating" not in fields) if watchlist is None else watchlist
    entries: list[RawEntry] = []
    for row in reader:
        title_type = (row.get("Title Type") or "").strip().lower()
        if title_type and title_type not in IMDB_FILM_TYPES:
            continue
        title = (row.get("Title") or "").strip()
        imdb_id = _clean_imdb(row.get("Const"))
        year = parse_year(row.get("Year"))
        slug = slug_from_name(title, year) or imdb_id
        if not slug:
            continue
        rating = None if is_watchlist else parse_rating_10(row.get("Your Rating"))
        date = _iso_date(row.get("Created") if is_watchlist else row.get("Date Rated"))
        entries.append(
            RawEntry(
                slug=slug,
                title=title or slug,
                year=year,
                rating=rating,
                watched_date=date,
                imdb_id=imdb_id,
            )
        )

    if is_watchlist:
        items = to_watchlist_items(entries, artifact, "imdb")
        state.replace_watchlist(items)
        unresolved = [it.slug for it in items if it.film_id is None]
        counts = IngestCounts(total=0, new=0, updated=0)
        state.record_ingest_run("imdb", {"path": path.name, "kind": "watchlist"}, counts)
        return IngestResult(source="imdb", counts=counts, unresolved=unresolved)

    unique = _dedupe_watches(_canonicalize(entries, artifact))
    film_ids, unresolved = resolve_slugs(unique, artifact, state)
    counts = state.upsert_watch_events(to_watch_events(unique, film_ids, "imdb"))
    state.record_ingest_run("imdb", {"path": path.name, "kind": "ratings"}, counts)
    return IngestResult(source="imdb", counts=counts, unresolved=unresolved)


# -- Trakt (.zip / .json / .csv) ---------------------------------------------
def _trakt_movie_entry(
    obj: dict,
    *,
    rating: float | None = None,
    date: str | None = None,
) -> RawEntry | None:
    if not isinstance(obj, dict):
        return None
    item_type = str(obj.get("type") or "").strip().lower()
    if item_type and item_type != "movie":
        return None
    movie = obj.get("movie") if isinstance(obj.get("movie"), dict) else None
    if movie is None:
        if any(k in obj for k in ("show", "episode", "season", "person", "list")):
            return None
        movie = obj
    ids = movie.get("ids") if isinstance(movie.get("ids"), dict) else {}
    title = str(movie.get("title") or "").strip()
    year = parse_year(movie.get("year"))
    imdb_id = _clean_imdb(ids.get("imdb"))
    tmdb_id = _parse_int(ids.get("tmdb"))
    slug = str(ids.get("slug") or "").strip() or slug_from_name(title, year) or imdb_id
    if not slug or (not title and not imdb_id and tmdb_id is None):
        return None
    return RawEntry(
        slug=slug,
        title=title or slug,
        year=year,
        rating=rating,
        watched_date=date,
        imdb_id=imdb_id,
        tmdb_id=tmdb_id,
    )


def _trakt_key(e: RawEntry) -> str:
    return e.imdb_id or (f"tmdb:{e.tmdb_id}" if e.tmdb_id is not None else e.slug)


def _ingest_trakt_list(
    items: list,
    hint: str,
    history: list[RawEntry],
    ratings: list[RawEntry],
    watched: list[RawEntry],
    watchlist: list[RawEntry],
) -> None:
    h = hint.lower()
    for item in items:
        if not isinstance(item, dict):
            continue
        is_wl = "watchlist" in h or (
            "listed_at" in item and "watched_at" not in item and "rating" not in item
        )
        if is_wl:
            entry = _trakt_movie_entry(item, date=_iso_date(item.get("listed_at")))
            if entry:
                watchlist.append(entry)
        elif item.get("rating") is not None or "ratings" in h:
            r = parse_rating_10(item.get("rating"))
            entry = _trakt_movie_entry(
                item, rating=r, date=_iso_date(item.get("rated_at") or item.get("watched_at"))
            )
            if entry:
                ratings.append(entry)
        elif "watched_at" in item or "history" in h:
            entry = _trakt_movie_entry(item, date=_iso_date(item.get("watched_at")))
            if entry:
                history.append(entry)
        else:
            entry = _trakt_movie_entry(
                item, date=_iso_date(item.get("last_watched_at") or item.get("watched_at"))
            )
            if entry:
                watched.append(entry)


def _collect_trakt_json(
    data: object,
    hint: str,
    history: list[RawEntry],
    ratings: list[RawEntry],
    watched: list[RawEntry],
    watchlist: list[RawEntry],
) -> None:
    if isinstance(data, list):
        _ingest_trakt_list(data, hint, history, ratings, watched, watchlist)
    elif isinstance(data, dict):
        for key, val in data.items():
            if isinstance(val, list) and any(
                k in key.lower() for k in ("history", "watched", "rating", "watchlist", "movie")
            ):
                _ingest_trakt_list(val, key, history, ratings, watched, watchlist)


def _parse_trakt_csv(
    text: str, name: str
) -> tuple[list[RawEntry], list[RawEntry], list[RawEntry], list[RawEntry]]:
    reader = csv.DictReader(io.StringIO(text))
    fields = {f.strip().lower() for f in (reader.fieldnames or ())}
    if "title" not in fields or not (fields & TRAKT_CSV_HINTS):
        raise IngestError(
            f"{name} is not a recognized Trakt CSV (got columns {sorted(fields)})"
        )
    history: list[RawEntry] = []
    ratings: list[RawEntry] = []
    watched: list[RawEntry] = []
    watchlist: list[RawEntry] = []
    is_wl_file = "watchlist" in name.lower() or (
        "listed_at" in fields and "watched_at" not in fields and "rating" not in fields
    )
    for raw in reader:
        row = {k.strip().lower(): (v or "").strip() for k, v in raw.items() if k}
        item_type = row.get("type", "").lower()
        if item_type and item_type != "movie":
            continue
        title = row.get("title", "")
        year = parse_year(row.get("year"))
        imdb_id = _clean_imdb(row.get("imdb_id") or row.get("imdb"))
        tmdb_id = _parse_int(row.get("tmdb_id") or row.get("tmdb"))
        slug = row.get("slug") or slug_from_name(title, year) or imdb_id
        if not slug:
            continue
        rating = parse_rating_10(row.get("rating"))
        if is_wl_file:
            watchlist.append(
                RawEntry(
                    slug=slug,
                    title=title or slug,
                    year=year,
                    watched_date=_iso_date(row.get("listed_at")),
                    imdb_id=imdb_id,
                    tmdb_id=tmdb_id,
                )
            )
        elif rating is not None:
            ratings.append(
                RawEntry(
                    slug=slug,
                    title=title or slug,
                    year=year,
                    rating=rating,
                    watched_date=_iso_date(row.get("rated_at") or row.get("watched_at")),
                    imdb_id=imdb_id,
                    tmdb_id=tmdb_id,
                )
            )
        else:
            history.append(
                RawEntry(
                    slug=slug,
                    title=title or slug,
                    year=year,
                    watched_date=_iso_date(row.get("watched_at") or row.get("last_watched_at")),
                    imdb_id=imdb_id,
                    tmdb_id=tmdb_id,
                )
            )
    return history, ratings, watched, watchlist


def _merge_trakt_watches(
    history: list[RawEntry],
    ratings: list[RawEntry],
    watched: list[RawEntry],
) -> list[RawEntry]:
    """Attach Trakt ratings onto history/watched entries so dates and ratings combine."""
    rating_by_key = {_trakt_key(r): r.rating for r in ratings if r.rating is not None}
    merged: list[RawEntry] = []
    seen_keys: set[str] = set()
    for e in history:
        k = _trakt_key(e)
        seen_keys.add(k)
        r = rating_by_key.get(k)
        merged.append(
            e
            if r is None or e.rating is not None
            else RawEntry(
                slug=e.slug,
                title=e.title,
                year=e.year,
                rating=r,
                watched_date=e.watched_date,
                imdb_id=e.imdb_id,
                tmdb_id=e.tmdb_id,
            )
        )
    for e in ratings:
        k = _trakt_key(e)
        if k not in seen_keys:
            seen_keys.add(k)
            merged.append(e)
    for e in watched:
        k = _trakt_key(e)
        if k not in seen_keys:
            seen_keys.add(k)
            merged.append(e)
    return merged


def ingest_from_trakt(path: str | Path, *, state, artifact) -> IngestResult:
    """Ingest a Trakt GDPR `.zip`, Trakt API `.json`, or Trakt VIP `.csv` export."""
    p = Path(path)
    if not p.exists():
        raise IngestError(f"Trakt export not found: {p}")

    history: list[RawEntry] = []
    ratings: list[RawEntry] = []
    watched: list[RawEntry] = []
    watchlist: list[RawEntry] = []
    has_watchlist = False

    suffix = p.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(p) as archive:
            json_members = [
                m for m in archive.namelist() if m.lower().endswith(".json") and not m.endswith("/")
            ]
            if not json_members:
                raise IngestError(
                    f"{p.name} contains no Trakt JSON files; members: {archive.namelist()}"
                )
            for name in json_members:
                low = name.lower()
                if any(
                    skip in low
                    for skip in ("show", "episode", "season", "comment", "profile", "like")
                ):
                    continue
                if "watchlist" in low:
                    has_watchlist = True
                try:
                    data = json.loads(_decode_text(archive.read(name)))
                except json.JSONDecodeError as exc:
                    raise IngestError(f"{p.name}:{name} is not valid JSON: {exc}") from exc
                _collect_trakt_json(data, name, history, ratings, watched, watchlist)
    elif suffix == ".json":
        try:
            data = json.loads(_decode_text(p.read_bytes()))
        except json.JSONDecodeError as exc:
            raise IngestError(f"{p.name} is not valid JSON: {exc}") from exc
        if "watchlist" in p.name.lower() or (isinstance(data, dict) and "watchlist" in data):
            has_watchlist = True
        _collect_trakt_json(data, p.name, history, ratings, watched, watchlist)
    elif suffix == ".csv":
        history, ratings, watched, watchlist = _parse_trakt_csv(
            _decode_text(p.read_bytes()), p.name
        )
        has_watchlist = bool(watchlist)
    else:
        raise IngestError(
            f"unsupported Trakt export extension {suffix!r}; expected .zip, .json, or .csv"
        )

    if not (history or ratings or watched or watchlist or has_watchlist):
        raise IngestError(f"{p.name} contained no Trakt movie entries")

    merged = _merge_trakt_watches(history, ratings, watched)
    watches = _dedupe_watches(_canonicalize(merged, artifact))
    unresolved: list[str] = []
    if watches:
        film_ids, unresolved = resolve_slugs(watches, artifact, state)
        counts = state.upsert_watch_events(to_watch_events(watches, film_ids, "trakt"))
    else:
        counts = IngestCounts(total=0, new=0, updated=0)

    if watchlist or has_watchlist:
        items = to_watchlist_items(watchlist, artifact, "trakt")
        state.replace_watchlist(items)
        if not watches:
            unresolved = [it.slug for it in items if it.film_id is None]

    state.record_ingest_run("trakt", {"path": p.name}, counts)
    return IngestResult(source="trakt", counts=counts, unresolved=unresolved)


# -- Auto-detect entry point -------------------------------------------------
def ingest_from_path(path: str | Path, *, state, artifact) -> IngestResult:
    """Detect Letterboxd `.zip`, IMDb `.csv`, or Trakt `.zip`/`.json`/`.csv` and ingest it."""
    p = Path(path)
    if not p.exists():
        raise IngestError(f"export file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(p) as archive:
            names = set(archive.namelist())
        if names & LETTERBOXD_MEMBERS:
            return ingest_from_zip(p, state=state, artifact=artifact)
        if any(n.lower().endswith(".json") for n in names):
            return ingest_from_trakt(p, state=state, artifact=artifact)
        return ingest_from_zip(p, state=state, artifact=artifact)

    if suffix == ".json":
        return ingest_from_trakt(p, state=state, artifact=artifact)

    if suffix == ".csv":
        text = _decode_text(p.read_bytes())
        reader = csv.DictReader(io.StringIO(text))
        fields = set(reader.fieldnames or ())
        lower_fields = {f.strip().lower() for f in fields}
        if {"Const", "Title"} <= fields:
            return ingest_from_imdb(p, state=state, artifact=artifact)
        if "title" in lower_fields and (lower_fields & TRAKT_CSV_HINTS):
            return ingest_from_trakt(p, state=state, artifact=artifact)
        raise IngestError(
            f"{p.name} is neither an IMDb CSV (needs Const, Title) nor a Trakt CSV "
            f"(needs title + trakt_id/imdb_id/tmdb_id); got {sorted(fields)}"
        )

    raise IngestError(
        f"unsupported export file {p.name!r}; "
        "expected Letterboxd .zip, IMDb .csv, or Trakt .zip/.json/.csv"
    )
