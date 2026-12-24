"""Parse a Letterboxd export `.zip` into normalized watch events.

Uses only the stdlib: exports are plain CSV inside a zip.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

from reelith.ingest.models import (
    IngestResult,
    RawEntry,
    parse_rating,
    parse_year,
    resolve_slugs,
    slug_from_name,
    slug_from_uri,
    to_watch_events,
    to_watchlist_items,
)

DIARY_NAME = "diary.csv"
RATINGS_NAME = "ratings.csv"
WATCHED_NAME = "watched.csv"
LIKES_NAME = "likes/films.csv"
WATCHLIST_NAME = "watchlist.csv"

DIARY_COLUMNS = {"Date", "Name", "Year", "Letterboxd URI"}
RATINGS_COLUMNS = {"Name", "Year", "Letterboxd URI", "Rating"}
WATCHED_COLUMNS = {"Name", "Year", "Letterboxd URI"}


class IngestError(RuntimeError):
    """The archive is missing expected members or columns."""


def _read_csv(archive: zipfile.ZipFile, name: str) -> list[dict[str, str]] | None:
    try:
        member = archive.getinfo(name)
    except KeyError:
        return None
    raw = archive.read(member)
    # Letterboxd exports carry a BOM; plain utf-8 leaves \ufeff on the first key
    # and every lookup of that column silently fails.
    text = raw.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def _require(obj: dict[str, str], name: str, columns: set[str]) -> None:
    got = set(obj)
    missing = columns - got
    if missing:
        raise IngestError(
            f"{name} is missing column(s) {sorted(missing)}; it has {sorted(got)}. "
            "Export formats change — update the parser rather than guessing."
        )


def _entries_from(rows: list[dict[str, str]], source: str, with_date: bool) -> list[RawEntry]:
    out: list[RawEntry] = []
    for i, row in enumerate(rows, start=2):  # row 1 is the header
        uri = row.get("Letterboxd URI", "")
        name = (row.get("Name") or "").strip()
        year = parse_year(row.get("Year"))
        slug = slug_from_uri(uri) or slug_from_name(name, year)
        if not slug:
            raise IngestError(f"{source} row {i}: no film in URI {uri!r} and no Name")
        if "Rating" in row and parse_rating(row.get("Rating")) is not None:
            rating = parse_rating(row.get("Rating"))
        elif "Rating10" in row and parse_rating(row.get("Rating10")):
            # ratings.csv in some exports reports 0.5-5 directly; Rating10 is a
            # different scale and must not be trusted without conversion.
            rating = None
        else:
            rating = None
        out.append(
            RawEntry(
                slug=slug,
                title=name,
                year=year,
                rating=rating,
                watched_date=(row.get("Date") or "").strip() or None if with_date else None,
            )
        )
    return out


def ingest_from_zip(zip_path: str | Path, *, state, artifact) -> IngestResult:
    """Read diary.csv, ratings.csv, watched.csv, and likes/films.csv from an export zip."""
    path = Path(zip_path)
    if not path.exists():
        raise IngestError(f"export archive not found: {path}")

    entries: list[RawEntry] = []
    watchlist_entries: list[RawEntry] | None = None
    seen_slugs: set[str] = set()
    liked_slugs: set[str] = set()
    with zipfile.ZipFile(path) as archive:
        diary = _read_csv(archive, DIARY_NAME)
        ratings = _read_csv(archive, RATINGS_NAME)
        watched = _read_csv(archive, WATCHED_NAME)
        likes = _read_csv(archive, LIKES_NAME)
        watchlist = _read_csv(archive, WATCHLIST_NAME)
        if diary is None and ratings is None and watched is None and watchlist is None:
            raise IngestError(
                f"{path.name} contains neither {DIARY_NAME}, {RATINGS_NAME}, "
                f"{WATCHED_NAME}, nor {WATCHLIST_NAME}; members: {archive.namelist()}"
            )
        if watchlist is not None:
            if watchlist:
                _require(watchlist[0], WATCHLIST_NAME, WATCHED_COLUMNS)
            watchlist_entries = _entries_from(watchlist, WATCHLIST_NAME, with_date=True)
        liked_entries: list[RawEntry] = []
        if likes is not None:
            if likes:
                _require(likes[0], LIKES_NAME, WATCHED_COLUMNS)
            liked_entries = _entries_from(likes, LIKES_NAME, with_date=False)
            liked_slugs = {e.slug for e in liked_entries}
        if diary is not None:
            if diary:
                _require(diary[0], DIARY_NAME, DIARY_COLUMNS)
            diary_entries = _entries_from(diary, DIARY_NAME, with_date=True)
            seen_slugs.update(e.slug for e in diary_entries)
            entries.extend(diary_entries)
        if ratings is not None:
            if ratings:
                _require(ratings[0], RATINGS_NAME, RATINGS_COLUMNS)
            # Ratings-only films were watched too: NULL date, still masked. A film
            # already in the diary is NOT re-added — the diary row carries the date
            # and this row would be a duplicate event, not a second watch.
            rating_entries = [
                e
                for e in _entries_from(ratings, RATINGS_NAME, with_date=False)
                if e.slug not in seen_slugs
            ]
            seen_slugs.update(e.slug for e in rating_entries)
            entries.extend(rating_entries)
        if watched is not None:
            if watched:
                _require(watched[0], WATCHED_NAME, WATCHED_COLUMNS)
            watched_entries = [
                e
                for e in _entries_from(watched, WATCHED_NAME, with_date=False)
                if e.slug not in seen_slugs
            ]
            seen_slugs.update(e.slug for e in watched_entries)
            entries.extend(watched_entries)
        if liked_entries:
            entries.extend(e for e in liked_entries if e.slug not in seen_slugs)

    # Rewatches are real separate events (same slug, different date), so the key
    # stays (slug, date) among diary rows.
    deduped: dict[tuple[str, str | None], RawEntry] = {}
    for e in entries:
        is_liked = e.liked or e.slug in liked_slugs
        key = (e.slug, e.watched_date)
        if key not in deduped:
            deduped[key] = (
                e
                if is_liked == e.liked
                else RawEntry(
                    slug=e.slug,
                    title=e.title,
                    year=e.year,
                    rating=e.rating,
                    watched_date=e.watched_date,
                    liked=is_liked,
                )
            )
        else:
            prev = deduped[key]
            deduped[key] = RawEntry(
                slug=prev.slug,
                title=prev.title or e.title,
                year=prev.year or e.year,
                rating=prev.rating if prev.rating is not None else e.rating,
                watched_date=prev.watched_date,
                liked=prev.liked or is_liked,
            )
    unique = list(deduped.values())

    film_ids, unresolved = resolve_slugs(unique, artifact, state)
    counts = state.upsert_watch_events(to_watch_events(unique, film_ids, "zip"))
    if watchlist_entries is not None:
        state.replace_watchlist(to_watchlist_items(watchlist_entries, artifact, "zip"))
    state.record_ingest_run("zip", {"path": path.name}, counts)
    return IngestResult(source="zip", counts=counts, unresolved=unresolved)
