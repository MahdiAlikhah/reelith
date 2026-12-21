"""Ingest tests: zip parsing, slug resolution, scraper fixtures, rate limiting."""

from __future__ import annotations

import asyncio
import zipfile
from pathlib import Path

import pytest

from reelith.artifact import Artifact
from reelith.ingest import archive, scraper
from reelith.ingest.fetcher import RateLimiter
from reelith.ingest.models import parse_rating, parse_year, slug_from_uri
from reelith.state import StateStore

from .fixtures_html import (
    DIARY_EMPTY,
    DIARY_PAGE_1,
    DIARY_PAGE_2,
    RATINGS_PAGE_1,
    RATINGS_PAGE_2,
)

DIARY_CSV = (
    "Date,Name,Year,Letterboxd URI\n"
    "2024-01-02,Parasite,2019,https://letterboxd.com/film/parasite-2019/\n"
    "2024-02-14,Portrait of a Lady on Fire,2019,"
    "https://letterboxd.com/film/portrait-of-a-lady-on-fire-2019/\n"
    "2024-03-01,Oldboy,2003,https://letterboxd.com/film/oldboy-2003/\n"
)

RATINGS_CSV = (
    "Date,Name,Year,Letterboxd URI,Rating\n"
    "2024-01-02,Parasite,2019,https://letterboxd.com/film/parasite-2019/,5.0\n"
    "2024-03-01,Oldboy,2003,https://letterboxd.com/film/oldboy-2003/,3.5\n"
    "2024-04-01,In the Mood for Love,2000,"
    "https://letterboxd.com/film/in-the-mood-for-love-2000/,5.0\n"
)


def build_zip(path: Path, *, diary: str = DIARY_CSV, ratings: str = RATINGS_CSV, bom=True):
    enc = "utf-8-sig" if bom else "utf-8"
    with zipfile.ZipFile(path, "w") as z:
        if diary is not None:
            z.writestr("diary.csv", diary.encode(enc))
        if ratings is not None:
            z.writestr("ratings.csv", ratings.encode(enc))
    return path


@pytest.fixture
def state(tmp_dir):
    with StateStore(tmp_dir / "s.db") as s:
        yield s


@pytest.fixture(scope="module")
def artifact() -> Artifact:
    # The toy fixture only has toy slugs, so every real slug is unresolved;
    # resolution logic itself is covered separately with a stub artifact.
    return Artifact("fixtures/toy")


class StubArtifact:
    """Minimal sidecar stand-in so resolution paths can be exercised."""

    def __init__(self, films: dict[str, tuple[int, str, int | None]]):
        self._films = films

    def by_slug(self, slug):
        hit = self._films.get(slug)
        if not hit:
            return None
        return type("F", (), {"film_id": hit[0], "title": hit[1], "year": hit[2]})()

    def by_title(self, title, year=None):
        for fid, t, y in self._films.values():
            if t.casefold() == title.casefold() and (year is None or y == year):
                return type("F", (), {"film_id": fid, "title": t, "year": y})()
        return None


# -- helpers ---------------------------------------------------------------
@pytest.mark.parametrize(
    "uri,slug",
    [
        ("https://letterboxd.com/film/parasite-2019/", "parasite-2019"),
        ("https://letterboxd.com/film/oldboy-2003", "oldboy-2003"),
        ("", None),
        (None, None),
    ],
)
def test_slug_from_uri(uri, slug):
    assert slug_from_uri(uri) == slug


@pytest.mark.parametrize(
    "raw,expected",
    [("4.5", 4.5), ("5", 5.0), ("0.5", 0.5), ("", None), ("7", None), ("abc", None)],
)
def test_parse_rating(raw, expected):
    assert parse_rating(raw) == expected


@pytest.mark.parametrize(
    "raw,expected", [("2019", 2019), ("", None), ("nope", None), ("1200", None)]
)
def test_parse_year(raw, expected):
    assert parse_year(raw) == expected


# -- zip -------------------------------------------------------------------
def test_zip_ingest_reads_both_files(tmp_dir, state):
    z = build_zip(tmp_dir / "export.zip")
    stub = StubArtifact(
        {
            "parasite-2019": (1, "Parasite", 2019),
            "oldboy-2003": (2, "Oldboy", 2003),
            "portrait-of-a-lady-on-fire-2019": (3, "Portrait of a Lady on Fire", 2019),
            "in-the-mood-for-love-2000": (4, "In the Mood for Love", 2000),
        }
    )
    result = archive.ingest_from_zip(z, state=state, artifact=stub)
    assert result.counts.new == 4
    assert state.watched_film_ids() == {1, 2, 3, 4}


def test_zip_handles_bom(tmp_dir, state):
    z = build_zip(tmp_dir / "bom.zip")
    result = archive.ingest_from_zip(z, state=state, artifact=StubArtifact({}))
    # A missed BOM would drop every row (first column key carries \ufeff):
    # 3 diary films + 1 ratings-only film (In the Mood for Love).
    assert result.counts.new == 4


def test_zip_ratings_only_rows_get_null_date_and_mask(tmp_dir, state):
    z = build_zip(tmp_dir / "ratings.zip", diary=None)
    stub = StubArtifact({"parasite-2019": (1, "Parasite", 2019)})
    archive.ingest_from_zip(z, state=state, artifact=stub)
    assert 1 in state.watched_film_ids()


def test_zip_reingest_idempotent(tmp_dir, state):
    z = build_zip(tmp_dir / "again.zip")
    stub = StubArtifact({"parasite-2019": (1, "Parasite", 2019)})
    first = archive.ingest_from_zip(z, state=state, artifact=stub)
    second = archive.ingest_from_zip(z, state=state, artifact=stub)
    assert first.counts.new == 4
    assert second.counts.new == 0


def test_zip_unresolved_slugs_recorded(tmp_dir, state):
    z = build_zip(tmp_dir / "unres.zip")
    result = archive.ingest_from_zip(z, state=state, artifact=StubArtifact({}))
    assert len(result.unresolved) == 4
    assert state.watched_film_ids() == set()


def test_zip_title_fallback_resolution(tmp_dir, state):
    # Slug missing from the artifact but the normalized title matches.
    stub = StubArtifact({"other-slug": (9, "Parasite", 2019)})
    z = build_zip(
        tmp_dir / "fallback.zip",
        diary="Date,Name,Year,Letterboxd URI\n"
        "2024-01-02,Parasite,2019,https://letterboxd.com/film/unknown-slug-2019/\n",
        ratings=None,
    )
    archive.ingest_from_zip(z, state=state, artifact=stub)
    assert 9 in state.watched_film_ids()


def test_zip_missing_both_files_raises(tmp_dir, state):
    p = tmp_dir / "empty.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("reviews.csv", b"a,b\n")
    with pytest.raises(archive.IngestError, match="neither"):
        archive.ingest_from_zip(p, state=state, artifact=StubArtifact({}))


def test_zip_bad_columns_raise_with_actual(tmp_dir, state):
    z = build_zip(
        tmp_dir / "bad.zip",
        diary="Day,Film,Released,URI\n2024-01-02,Parasite,2019,"
        "https://letterboxd.com/film/parasite-2019/\n",
        ratings=None,
    )
    with pytest.raises(archive.IngestError, match="missing column"):
        archive.ingest_from_zip(z, state=state, artifact=StubArtifact({}))


def test_zip_missing_file_raises(tmp_dir, state):
    with pytest.raises(archive.IngestError, match="not found"):
        archive.ingest_from_zip(tmp_dir / "nope.zip", state=state, artifact=StubArtifact({}))


def test_zip_records_its_own_source(tmp_dir, state):
    """SPEC §7.7 requires the ingest path on every watch event."""
    z = build_zip(tmp_dir / "src.zip")
    archive.ingest_from_zip(z, state=state, artifact=StubArtifact({}))
    with state._lock:
        rows = state._conn.execute("SELECT DISTINCT source FROM watch_event").fetchall()
    assert [r["source"] for r in rows] == ["zip"]


# -- scraper parsing -------------------------------------------------------
def test_parse_diary_page():
    rows = scraper.parse_diary_page(DIARY_PAGE_1)
    assert [r.slug for r in rows] == ["parasite-2019", "portrait-of-a-lady-on-fire-2019"]
    assert rows[0].rating == 5.0
    assert rows[1].rating == 4.5
    assert rows[0].watched_date == "2024-01-02"
    assert rows[1].liked is True
    assert rows[1].year == 2019


def test_parse_diary_page_second():
    rows = scraper.parse_diary_page(DIARY_PAGE_2)
    assert rows[0].slug == "oldboy-2003"
    assert rows[0].rating == 3.5


def test_parse_empty_diary_page_is_empty():
    assert scraper.parse_diary_page(DIARY_EMPTY) == []


def test_parse_ratings_page():
    rows = scraper.parse_ratings_page(RATINGS_PAGE_1)
    assert [r.slug for r in rows] == ["parasite-2019", "oldboy-2003"]
    assert rows[0].rating == 5.0
    assert rows[1].rating == 3.5
    assert rows[0].title == "Parasite"
    assert rows[0].watched_date is None


def test_parse_ratings_page_unrated_and_year():
    rows = scraper.parse_ratings_page(RATINGS_PAGE_2)
    assert rows[1].slug == "unrated-film-2021"
    assert rows[1].rating is None
    assert rows[0].year == 2000


def test_unexpected_dom_raises_with_context():
    with pytest.raises(scraper.ScrapeError, match="diary"):
        scraper.parse_diary_page('<table class="diary"><tr><td>no link</td></tr></table>')


# -- scraper parity --------------------------------------------------------
class FakeFetcher:
    """Serves canned pages by URL; None means 404."""

    def __init__(self, pages: dict[str, str | None]):
        self.pages = pages
        self.calls: list[str] = []

    async def get(self, url: str) -> str | None:
        self.calls.append(url)
        return self.pages.get(url)


def _scraper_pages():
    base = "https://letterboxd.com/tester"
    return {
        f"{base}/films/diary/page/1/": DIARY_PAGE_1,
        f"{base}/films/diary/page/2/": DIARY_PAGE_2,
        f"{base}/films/diary/page/3/": None,
        f"{base}/films/ratings/page/1/": RATINGS_PAGE_1,
        f"{base}/films/ratings/page/2/": RATINGS_PAGE_2,
        f"{base}/films/ratings/page/3/": None,
    }


def test_scraper_matches_zip_rows(state):
    stub = StubArtifact(
        {
            "parasite-2019": (1, "Parasite", 2019),
            "oldboy-2003": (2, "Oldboy", 2003),
            "portrait-of-a-lady-on-fire-2019": (3, "Portrait of a Lady on Fire", 2019),
            "in-the-mood-for-love-2000": (4, "In the Mood for Love", 2000),
            "unrated-film-2021": (5, "Unrated Film", 2021),
        }
    )
    fake = FakeFetcher(_scraper_pages())
    result = asyncio.run(
        scraper.ingest_from_username("tester", state=state, artifact=stub, fetch=fake)
    )
    assert result.source == "scrape"
    assert result.counts.new == 5
    assert state.watched_film_ids() == {1, 2, 3, 4, 5}
    # Pagination stopped at the 404 rather than spinning to max_pages.
    assert sum(1 for c in fake.calls if "diary" in c) == 3


def test_scraper_pagination_capped():
    fake = FakeFetcher(
        {f"https://letterboxd.com/x/films/diary/page/{p}/": DIARY_PAGE_2 for p in range(1, 20)}
    )
    rows = asyncio.run(
        scraper._paginate(
            fake,
            lambda p: f"https://letterboxd.com/x/films/diary/page/{p}/",
            scraper.parse_diary_page,
            3,
            "diary",
        )
    )
    assert len(rows) == 3


def test_scraper_rejects_bad_username(state):
    with pytest.raises(scraper.ScrapeError, match="invalid username"):
        asyncio.run(
            scraper.ingest_from_username(
                "bad/name", state=state, artifact=StubArtifact({}), fetch=FakeFetcher({})
            )
        )


# -- rate limiter ----------------------------------------------------------
def test_rate_limiter_enforces_spacing():
    """With a fake clock, request starts must be >= rate apart."""
    clock = {"t": 0.0}
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        clock["t"] += delay

    limiter = RateLimiter(rate=1.0, jitter=0.0)
    limiter._now = lambda: clock["t"]
    limiter._sleep = fake_sleep

    async def run():
        for _ in range(5):
            await limiter.wait()

    asyncio.run(run())
    assert limiter.calls == 5
    # First call is free, the rest each wait a full rate (jitter disabled).
    assert len(sleeps) == 4
    assert all(abs(s - 1.0) < 1e-9 for s in sleeps)


def test_rate_limiter_jitter_stays_above_rate():
    clock = {"t": 0.0}
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        clock["t"] += delay

    limiter = RateLimiter(rate=1.0, jitter=0.25)
    limiter._now = lambda: clock["t"]
    limiter._sleep = fake_sleep

    async def run():
        for _ in range(6):
            await limiter.wait()

    asyncio.run(run())
    assert all(s >= 1.0 for s in sleeps), sleeps


def test_shared_limiter_serializes_concurrent_tasks():
    clock = {"t": 0.0}
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        clock["t"] += delay

    limiter = RateLimiter(rate=1.0, jitter=0.0)
    limiter._now = lambda: clock["t"]
    limiter._sleep = fake_sleep

    async def run():
        await asyncio.gather(*(limiter.wait() for _ in range(4)))

    asyncio.run(run())
    assert limiter.calls == 4
    assert len(sleeps) == 3


def test_zip_with_short_link_uris_matches_by_name_and_year(tmp_dir, state):
    header = "Date,Name,Year,Letterboxd URI,Rating\n"
    z = build_zip(
        tmp_dir / "short.zip",
        diary=header + "2024-01-02,Parasite,2019,https://boxd.it/aaaa,5.0\n",
        ratings=header + "2024-01-02,Parasite,2019,https://boxd.it/bbbb,5.0\n",
    )
    result = archive.ingest_from_zip(
        z, state=state, artifact=StubArtifact({"p": (1, "Parasite", 2019)})
    )
    assert result.counts.total == 1  # different short links, one film
    assert result.unresolved == []
    assert state.watched_film_ids() == {1}


def test_zip_reads_watched_and_likes(tmp_dir, state):
    watched_csv = (
        "Date,Name,Year,Letterboxd URI\n"
        "2024-01-02,Parasite,2019,https://letterboxd.com/film/parasite-2019/\n"
        "2024-05-01,Stalker,1979,https://letterboxd.com/film/stalker/\n"
    )
    likes_csv = (
        "Date,Name,Year,Letterboxd URI\n"
        "2024-01-02,Parasite,2019,https://letterboxd.com/film/parasite-2019/\n"
        "2024-06-01,Solaris,1972,https://letterboxd.com/film/solaris/\n"
    )
    z = tmp_dir / "full.zip"
    with zipfile.ZipFile(z, "w") as arc:
        arc.writestr("diary.csv", DIARY_CSV.encode("utf-8-sig"))
        arc.writestr("watched.csv", watched_csv.encode("utf-8-sig"))
        arc.writestr("likes/films.csv", likes_csv.encode("utf-8-sig"))

    stub = StubArtifact(
        {
            "parasite-2019": (1, "Parasite", 2019),
            "oldboy-2003": (2, "Oldboy", 2003),
            "portrait-of-a-lady-on-fire-2019": (3, "Portrait of a Lady on Fire", 2019),
            "stalker": (4, "Stalker", 1979),
            "solaris": (5, "Solaris", 1972),
        }
    )
    result = archive.ingest_from_zip(z, state=state, artifact=stub)
    assert result.counts.new == 5
    assert state.watched_film_ids() == {1, 2, 3, 4, 5}
    by_id = {r["film_id"]: r["liked"] for r in state.rated_history()}
    assert by_id[1] is True
    assert by_id[5] is True
    assert by_id[4] is False
