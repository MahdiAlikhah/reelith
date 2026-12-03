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
)

DIARY_NAME = "diary.csv"
RATINGS_NAME = "ratings.csv"

DIARY_COLUMNS = {"Date", "Name", "Year", "Letterboxd URI"}
RATINGS_COLUMNS = {"Name", "Year", "Letterboxd URI", "Rating"}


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
    """Read diary.csv + ratings.csv from an export zip into state."""
    path = Path(zip_path)
    if not path.exists():
        raise IngestError(f"export archive not found: {path}")

    entries: list[RawEntry] = []
    diary_slugs: set[str] = set()
    with zipfile.ZipFile(path) as archive:
        diary = _read_csv(archive, DIARY_NAME)
        ratings = _read_csv(archive, RATINGS_NAME)
        if diary is None and ratings is None:
            raise IngestError(
                f"{path.name} contains neither {DIARY_NAME} nor {RATINGS_NAME}; "
                f"members: {archive.namelist()}"
            )
        if diary is not None:
            if diary:
                _require(diary[0], DIARY_NAME, DIARY_COLUMNS)
            diary_entries = _entries_from(diary, DIARY_NAME, with_date=True)
            diary_slugs = {e.slug for e in diary_entries}
            entries.extend(diary_entries)
        if ratings is not None:
            if ratings:
                _require(ratings[0], RATINGS_NAME, RATINGS_COLUMNS)
            # Ratings-only films were watched too: NULL date, still masked. A film
            # already in the diary is NOT re-added — the diary row carries the date
            # and this row would be a duplicate event, not a second watch.
            entries.extend(
                e
                for e in _entries_from(ratings, RATINGS_NAME, with_date=False)
                if e.slug not in diary_slugs
            )

    # Rewatches are real separate events (same slug, different date), so the key
    # stays (slug, date) among diary rows.
    deduped: dict[tuple[str, str | None], RawEntry] = {}
    for e in entries:
        key = (e.slug, e.watched_date)
        if key not in deduped:
            deduped[key] = e
        else:
            prev = deduped[key]
            deduped[key] = RawEntry(
                slug=prev.slug,
                title=prev.title or e.title,
                year=prev.year or e.year,
                rating=prev.rating if prev.rating is not None else e.rating,
                watched_date=prev.watched_date,
                liked=prev.liked or e.liked,
            )
    unique = list(deduped.values())

    film_ids, unresolved = resolve_slugs(unique, artifact, state)
    counts = state.upsert_watch_events(to_watch_events(unique, film_ids, "zip"))
    state.record_ingest_run("zip", {"path": path.name}, counts)
    return IngestResult(source="zip", counts=counts, unresolved=unresolved)
