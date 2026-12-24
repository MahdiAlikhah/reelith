"""Scrape a public Letterboxd profile into normalized watch events.

Parsing is pinned to the recorded fixture DOM in `tests/fixtures/html/`. Anything
unexpected raises with row context — a silent drop would quietly un-mask a film
the user has seen, which is exactly the failure mode the spec forbids.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime

from bs4 import BeautifulSoup

from reelith.ingest.models import (
    IngestResult,
    RawEntry,
    parse_rating,
    resolve_slugs,
    slug_from_uri,
    to_watch_events,
    to_watchlist_items,
)

BASE = "https://letterboxd.com"
DIARY_PATH = "/{username}/films/diary/"
RATINGS_PATH = "/{username}/films/ratings/"
WATCHLIST_PATH = "/{username}/watchlist/"
RATED_CLASS_RE = re.compile(r"rated-(\d+)")


class ScrapeError(RuntimeError):
    """The page structure changed or a row could not be understood."""


def _row_container(el) -> str:
    return re.sub(r"\s+", " ", el.get("class", []) and " ".join(el.get("class")) or "?")


def _parse_rating_from_classes(el) -> float | None:
    """`rated-8` means 4.0 stars (N = 2 x stars)."""
    for tag in [el, *el.find_all(True)]:
        for cls in tag.get("class", []):
            m = RATED_CLASS_RE.fullmatch(cls)
            if m:
                return parse_rating(int(m.group(1)) / 2.0)
    return None


def parse_diary_page(html: str) -> list[RawEntry]:
    """Rows from one /films/diary/ page."""
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", class_=re.compile("diary"))
    if table is None:
        if soup.select_one("div.diary-list, ul.diary-list"):
            raise ScrapeError("diary page uses an unsupported layout (no table)")
        # Empty diary pages legitimately have no table.
        return []

    entries: list[RawEntry] = []
    rows = table.find_all("tr")
    for i, row in enumerate(rows, start=1):
        link = row.select_one("a[href*='/film/']")
        if link is None:
            continue
        slug = slug_from_uri(link.get("href", ""))
        if not slug:
            raise ScrapeError(f"diary row {i}: no slug in href {link.get('href')!r}")

        name = row.select_one("td.col-film a, h3 a, a.film-link")
        title = (name.get_text(strip=True) if name else "") or link.get("data-film-name", "")
        if not title:
            raise ScrapeError(f"diary row {i}: could not read a title (slug {slug})")

        year = None
        year_el = row.select_one("td.col-year, .film-year, span.year")
        if year_el:
            m = re.search(r"\d{4}", year_el.get_text())
            year = int(m.group()) if m else None

        date_el = row.select_one("td.col-day, time")
        watched = None
        if date_el:
            # Prefer the machine-readable datetime, else parse the visible date.
            raw = (date_el.get("datetime") or "").strip()
            m = re.search(r"\d{4}-\d{2}-\d{2}", raw)
            if m:
                watched = m.group()
            else:
                text = date_el.get_text(" ", strip=True)
                m = re.search(r"([A-Z][a-z]{2}) (\d{1,2}), (\d{4})", text)
                if m:
                    try:
                        watched = (
                            datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%b %d %Y")
                            .date()
                            .isoformat()
                        )
                    except ValueError:
                        watched = None

        entries.append(
            RawEntry(
                slug=slug,
                title=title,
                year=year,
                rating=_parse_rating_from_classes(row),
                watched_date=watched,
                liked=bool(row.select_one("span.icon-liked, .icon-liked, .has-icon-like")),
            )
        )
    if rows and not entries:
        # A table with rows but no film links means the markup changed; returning
        # an empty list here would silently unmask the whole diary.
        raise ScrapeError(
            f"diary table has {len(rows)} row(s) but no film links were parsed; "
            "the page layout likely changed"
        )
    return entries


def parse_ratings_page(html: str) -> list[RawEntry]:
    """Rows from one /films/ratings/ page (no watch dates)."""
    soup = BeautifulSoup(html, "lxml")
    posters = soup.select("li.poster-container, div.poster-container, .griditem")
    if not posters:
        if soup.find("table", class_=re.compile("ratings")):
            raise ScrapeError("ratings page uses an unsupported table layout")
        return []

    entries: list[RawEntry] = []
    for i, poster in enumerate(posters, start=1):
        link = poster.select_one("a[href*='/film/']")
        if link is None:
            continue
        slug = slug_from_uri(link.get("href", ""))
        if not slug:
            raise ScrapeError(f"ratings row {i}: no slug in href {link.get('href')!r}")
        img = poster.select_one("img")
        # `data-film-name` generally omits the year, so prefer the img alt text
        # which carries "(YYYY)".
        title = (img.get("alt") if img else None) or poster.get("data-film-name") or ""
        title = title.strip()
        if not title:
            raise ScrapeError(f"ratings row {i}: could not read a title (slug {slug})")
        year = None
        m = re.search(r"\((\d{4})\)\s*$", title)
        if m:
            year = int(m.group(1))
            title = title[: m.start()].strip()
        entries.append(
            RawEntry(
                slug=slug,
                title=title,
                year=year,
                rating=_parse_rating_from_classes(poster),
                watched_date=None,
                liked=False,
            )
        )
    if posters and not entries:
        raise ScrapeError(
            f"ratings page has {len(posters)} poster(s) but no film links were parsed; "
            "the page layout likely changed"
        )
    return entries


async def _paginate(
    fetch,
    build_url,
    parse,
    max_pages: int,
    label: str,
) -> list[RawEntry]:
    """Walk /page/N/ until a page is missing or empty, or max_pages is hit."""
    out: list[RawEntry] = []
    for page in range(1, max_pages + 1):
        url = build_url(page)
        html = await fetch.get(url)
        if html is None:
            break
        rows = parse(html)
        if not rows:
            break
        out.extend(rows)
    else:
        # Loop exhausted max_pages; that is a deliberate cap, not an error.
        pass
    return out


async def ingest_from_username(
    username: str,
    *,
    state,
    artifact,
    max_pages: int = 100,
    rate: float = 1.0,
    fetch=None,
) -> IngestResult:
    """Scrape diary + ratings concurrently behind one shared limiter."""
    if not username or "/" in username or " " in username:
        raise ScrapeError(f"invalid username {username!r}")

    from reelith.ingest.fetcher import Fetcher  # local: avoids a cycle at import

    owns_fetcher = fetch is None
    fetcher = fetch if fetch is not None else Fetcher(rate=rate)
    if owns_fetcher:
        await fetcher.__aenter__()
    try:

        def diary_url(page: int) -> str:
            return f"{BASE}{DIARY_PATH.format(username=username)}page/{page}/"

        def ratings_url(page: int) -> str:
            return f"{BASE}{RATINGS_PATH.format(username=username)}page/{page}/"

        def watchlist_url(page: int) -> str:
            return f"{BASE}{WATCHLIST_PATH.format(username=username)}page/{page}/"

        async def _safe_watchlist() -> list[RawEntry]:
            try:
                return await _paginate(fetcher, watchlist_url, parse_ratings_page, max_pages, "wl")
            except Exception:
                # Private or empty watchlists must never fail diary/ratings ingest.
                return []

        diary_entries, ratings_entries, watchlist_entries = await asyncio.gather(
            _paginate(fetcher, diary_url, parse_diary_page, max_pages, "diary"),
            _paginate(fetcher, ratings_url, parse_ratings_page, max_pages, "ratings"),
            _safe_watchlist(),
        )
    finally:
        if owns_fetcher:
            await fetcher.__aexit__(None, None, None)

    # Diary rows carry dates (rewatches are distinct events); ratings rows are
    # only added for films the diary did not already cover.
    merged: dict[tuple[str, str | None], RawEntry] = {}
    for e in diary_entries:
        merged[(e.slug, e.watched_date)] = e
    diary_slugs = {e.slug for e in diary_entries}
    for e in ratings_entries:
        if e.slug not in diary_slugs:
            merged.setdefault((e.slug, None), e)
    unique = list(merged.values())

    film_ids, unresolved = resolve_slugs(unique, artifact, state)
    counts = state.upsert_watch_events(to_watch_events(unique, film_ids, "scrape"))
    if watchlist_entries:
        state.replace_watchlist(to_watchlist_items(watchlist_entries, artifact, "scrape"))
    state.record_ingest_run("scrape", {"username": username}, counts)
    return IngestResult(source="scrape", counts=counts, unresolved=unresolved)
