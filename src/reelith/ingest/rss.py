"""Read a public Letterboxd profile from its RSS feed.

`/username/films/diary/` and `/films/ratings/` answer 403 to non-browser clients,
but `/username/rss/` still serves the last 100 diary entries as XML carrying the
watched date, film title, year, rating, liked flag, and the slug in the item link.

    shortcut: one feed page = at most 100 recent watches; older history needs the
    zip export. Upgrade when pagination becomes mandatory.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from reelith.ingest.models import (
    IngestResult,
    RawEntry,
    parse_rating,
    parse_year,
    resolve_slugs,
    slug_from_uri,
    to_watch_events,
)

BASE = "https://letterboxd.com"
RSS_PATH = "/{username}/rss/"

NS = {"letterboxd": "https://letterboxd.com"}


class RssError(RuntimeError):
    """The feed could not be read or did not look like a Letterboxd feed."""


def _text(item: ET.Element, tag: str) -> str | None:
    el = item.find(tag, NS)
    if el is None or el.text is None:
        return None
    return el.text.strip()


def parse_rss(xml_text: str) -> list[RawEntry]:
    """Rows from one RSS feed document."""
    if not xml_text or "<rss" not in xml_text:
        raise RssError(
            "response is not an RSS feed (profile may be private, or the feed "
            f"path changed). First 80 chars: {xml_text[:80]!r}"
        )
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        raise RssError(f"malformed RSS: {e}") from e

    entries: list[RawEntry] = []
    for item in root.iter("item"):
        slug = slug_from_uri(_text(item, "link") or "")
        if not slug:
            # No film link means it is not a watch (e.g. a list activity);
            # skipping is safe because nothing film-specific is being masked.
            continue
        title = _text(item, "letterboxd:filmTitle")
        if not title:
            raise RssError(f"item for slug {slug!r} has no film title")
        entries.append(
            RawEntry(
                slug=slug,
                title=title,
                year=parse_year(_text(item, "letterboxd:filmYear")),
                rating=parse_rating(_text(item, "letterboxd:memberRating")),
                watched_date=_text(item, "letterboxd:watchedDate"),
                liked=(_text(item, "letterboxd:memberLike") or "").lower() == "yes",
            )
        )
    return entries


async def ingest_from_rss(
    username: str,
    *,
    state,
    artifact,
    rate: float = 1.0,
    fetch=None,
) -> IngestResult:
    """Fetch the feed for `username` and record its watches."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", username or ""):
        raise RssError(f"invalid Letterboxd username: {username!r}")

    from reelith.ingest.fetcher import Fetcher  # local: avoids an import cycle

    owns_fetcher = fetch is None
    fetcher = fetch if fetch is not None else Fetcher(rate=rate)
    if owns_fetcher:
        await fetcher.__aenter__()
    try:
        xml_text = await fetcher.get(BASE + RSS_PATH.format(username=username))
    finally:
        if owns_fetcher:
            await fetcher.__aexit__(None, None, None)

    if xml_text is None:
        raise RssError(f"no RSS feed for {username!r} (404 — profile may not exist)")

    entries = parse_rss(xml_text)
    film_ids, unresolved = resolve_slugs(entries, artifact, state)
    counts = state.upsert_watch_events(to_watch_events(entries, film_ids, "rss"))
    state.record_ingest_run("rss", {"username": username}, counts)
    return IngestResult(source="rss", counts=counts, unresolved=unresolved)
