"""Normalized ingest models shared by the zip and scraper paths.

Both paths must produce identical `WatchEvent` rows for the same film, so the
conversion logic lives here rather than in either reader.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from reelith.state import WatchEvent, WatchlistItem

SLUG_RE = re.compile(r"/film/([^/?#]+)")


def slug_from_uri(uri: str) -> str | None:
    """`https://letterboxd.com/film/parasite-2019/` -> `parasite-2019`."""
    if not uri:
        return None
    m = SLUG_RE.search(uri)
    if m:
        return m.group(1)
    # Legacy behaviour kept: trailing path segment before a trailing slash.
    parts = [p for p in uri.split("/") if p]
    if parts and "film" in parts:
        i = parts.index("film")
        if i + 1 < len(parts):
            return parts[i + 1]
    return None


def slug_from_name(name: str, year: int | None) -> str | None:
    """Stand-in slug for a row whose URI names no film (e.g. a `boxd.it` short link).

    `name-year` is how Letterboxd tells same-named films apart; when no such
    slug exists, resolution falls through to matching title and year.
    """
    # ponytail: a film matched by title keeps this stand-in in history, so the same
    # watch ingested again from RSS can appear twice. Rewrite to the film's slug if
    # users mix the two sources.
    name = name.strip()
    if not name:
        return None
    folded = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    base = re.sub(r"[^a-z0-9]+", "-", folded.replace("'", "")).strip("-") or name.casefold()
    return f"{base}-{year}" if year else base


def parse_rating(value: str | None) -> float | None:
    """Letterboxd CSV ratings are 0.5..5.0; blank means unrated."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        rating = float(text)
    except ValueError:
        return None
    return rating if 0.5 <= rating <= 5.0 else None


def parse_rating_10(value: str | int | float | None) -> float | None:
    """Convert a 1..10 rating (IMDb, Trakt) to Letterboxd's 0.5..5.0 scale."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        rating = float(text)
    except ValueError:
        return None
    return round(rating / 2.0, 1) if 1.0 <= rating <= 10.0 else None


def parse_year(value: str | int | None) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        year = int(float(text))
    except ValueError:
        return None
    return year if 1870 <= year <= 2100 else None


@dataclass(frozen=True)
class RawEntry:
    """One row as read from a source, before resolution."""

    slug: str
    title: str
    year: int | None
    rating: float | None = None
    watched_date: str | None = None
    liked: bool = False
    imdb_id: str | None = None
    tmdb_id: int | None = None


@dataclass(frozen=True)
class IngestResult:
    source: str
    counts: object  # state.IngestCounts
    unresolved: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {
            "source": self.source,
            "new": self.counts.new,
            "total": self.counts.total,
            "unresolved": len(self.unresolved),
        }


def to_watch_events(
    entries: list[RawEntry], film_ids: dict[str, int], source: str = "zip"
) -> list[WatchEvent]:
    """Convert raw entries into state rows, resolving slugs where possible.

    `source` is the ingest path that produced the row ('zip' | 'scrape' | 'rss').
    SPEC §7.7 requires recording ingest provenance on every watch event.
    """
    events: list[WatchEvent] = []
    for e in entries:
        events.append(
            WatchEvent(
                film_id=film_ids.get(e.slug),
                slug=e.slug,
                title=e.title,
                year=e.year,
                watched_date=e.watched_date,
                rating=e.rating,
                liked=e.liked,
                source=source,
            )
        )
    return events


def resolve_film(entry: RawEntry, artifact):
    """Map one entry to an artifact Film: imdb_id -> tmdb_id -> slug -> title+year."""
    if entry.imdb_id:
        by_imdb = getattr(artifact, "by_imdb_id", None)
        if by_imdb is not None:
            film = by_imdb(entry.imdb_id)
            if film is not None:
                return film
    if entry.tmdb_id is not None:
        by_tmdb = getattr(artifact, "by_tmdb_id", None)
        if by_tmdb is not None:
            film = by_tmdb(entry.tmdb_id)
            if film is not None:
                return film
    film = artifact.by_slug(entry.slug)
    if film is None and entry.title:
        film = artifact.by_title(entry.title, entry.year)
    return film


def resolve_slugs(entries: list[RawEntry], artifact, state) -> tuple[dict[str, int], list[str]]:
    """Map entries to artifact film ids; record misses for later inspection."""
    film_ids: dict[str, int] = {}
    unresolved: list[str] = []
    for e in entries:
        film = resolve_film(e, artifact)
        if film is None:
            unresolved.append(e.slug)
            state.record_unresolved(e.slug, e.title, e.year)
        else:
            film_ids[e.slug] = film.film_id
    return film_ids, unresolved


def to_watchlist_items(
    entries: list[RawEntry], artifact, source: str = "zip"
) -> list[WatchlistItem]:
    """Resolve watchlist entries to artifact film_ids (deduped by canonical slug)."""
    seen: dict[str, WatchlistItem] = {}
    for e in entries:
        film = resolve_film(e, artifact)
        slug = getattr(film, "slug", None) or e.slug
        if slug in seen:
            continue
        seen[slug] = WatchlistItem(
            film_id=film.film_id if film is not None else None,
            slug=slug,
            title=e.title,
            year=e.year,
            added_date=e.watched_date,
            source=source,
        )
    return list(seen.values())


def canonical_path(path: str | Path) -> Path:
    return Path(path).expanduser()
