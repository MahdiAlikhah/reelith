"""Live Letterboxd lookups: similar films and metadata from public film pages.

The local index is a frozen snapshot, so a 2026 watch cannot anchor a query. The
film's public page, however, is server-rendered and carries a "Similar Films"
section whose slugs are overwhelmingly present in our index — 29 of 30 measured.
So a missing title is bridged with live platform data instead of hand-picked
proxies, and no API key is needed.

Only `/film/<slug>/` is fetched. robots.txt disallows `/films/year/*`,
`/*/genre/*` and `/*/by/*`, which is why those browse pages answer 403.

    shortcut: one film page per anchor, no caching beyond the typeahead-free
    slug guess; add a cache if anchor volume grows.
"""

from __future__ import annotations

import re

import httpx
from bs4 import BeautifulSoup

BASE = "https://letterboxd.com"
UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml",
}
MAX_SIMILAR = 10


class LetterboxdError(RuntimeError):
    """The page could not be read, or did not look like a film page."""


def slugify(title: str, year: int | None = None) -> str:
    """Letterboxd slugs are the title with punctuation collapsed to hyphens."""
    base = re.sub(r"[^a-z0-9]+", "-", (title or "").casefold()).strip("-")
    if not base:
        raise LetterboxdError(f"cannot slug an empty title: {title!r}")
    return f"{base}-{year}" if year else base


def page_url(slug: str) -> str:
    return f"{BASE}/film/{slug}/"


class LetterboxdClient:
    """Minimal reader for a public Letterboxd film page."""

    def __init__(self, transport: httpx.BaseTransport | None = None) -> None:
        self._transport = transport
        self.http_calls = 0

    def _get(self, url: str) -> httpx.Response:
        self.http_calls += 1
        with httpx.Client(transport=self._transport, timeout=20.0) as client:
            return client.get(url, headers=UA, follow_redirects=True)

    def find_slug(self, title: str, year: int | None = None) -> str | None:
        """The film's slug, or None when neither the dated nor bare URL exists."""
        for candidate in ([slugify(title, year), slugify(title)] if year else [slugify(title)]):
            resp = self._get(page_url(candidate))
            if resp.status_code == 200:
                return candidate
            if resp.status_code not in (404, 403):
                raise LetterboxdError(f"{resp.status_code} for {candidate}")
        return None

    def similar_slugs(self, slug: str) -> list[str]:
        """Slugs from the page's Similar Films section, in page order."""
        resp = self._get(page_url(slug))
        if resp.status_code == 404:
            raise LetterboxdError(f"no such film page: {slug}")
        if resp.status_code != 200:
            raise LetterboxdError(f"{resp.status_code} for {slug}")
        return _parse_similar(resp.text)

    def similar_for_title(self, title: str, year: int | None = None) -> list[str]:
        for candidate in [slugify(title, year), slugify(title)] if year else [slugify(title)]:
            resp = self._get(page_url(candidate))
            if resp.status_code == 200:
                return _parse_similar(resp.text)
            if resp.status_code not in (404, 403):
                raise LetterboxdError(f"{resp.status_code} for {candidate}")
        return []


def _parse_similar(html: str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    section = soup.select_one("section.related-films")
    if section is None:
        return []
    out: list[str] = []
    for div in section.select("div[data-item-slug]"):
        s = div.get("data-item-slug")
        if s and s not in out:
            out.append(s)
        if len(out) >= MAX_SIMILAR:
            break
    return out
