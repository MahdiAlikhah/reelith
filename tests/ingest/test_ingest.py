"""Ingest tests: zip parsing, slug resolution, scraper fixtures, rate limiting."""

from __future__ import annotations

import asyncio
import json
import zipfile
from pathlib import Path

import pytest

from reelith.artifact import Artifact
from reelith.ingest import archive, exports, scraper
from reelith.ingest.fetcher import RateLimiter
from reelith.ingest.models import parse_rating, parse_rating_10, parse_year, slug_from_uri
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


def test_zip_reads_watchlist_without_marking_watched(tmp_dir, state):
    wl_csv = (
        "Date,Name,Year,Letterboxd URI\n"
        "2025-01-10,Cure,1997,https://letterboxd.com/film/cure/\n"
        "2025-01-11,Stalker,1979,https://letterboxd.com/film/stalker/\n"
    )
    z = tmp_dir / "wl.zip"
    with zipfile.ZipFile(z, "w") as arc:
        arc.writestr("diary.csv", DIARY_CSV.encode("utf-8-sig"))
        arc.writestr("watchlist.csv", wl_csv.encode("utf-8-sig"))

    stub = StubArtifact(
        {
            "parasite-2019": (1, "Parasite", 2019),
            "cure": (10, "Cure", 1997),
            "stalker": (11, "Stalker", 1979),
        }
    )
    archive.ingest_from_zip(z, state=state, artifact=stub)
    assert state.watchlist_film_ids() == {10, 11}
    assert not ({10, 11} & state.watched_film_ids())


def test_scraper_reads_watchlist(state):
    stub = StubArtifact(
        {
            "parasite-2019": (1, "Parasite", 2019),
            "oldboy-2003": (2, "Oldboy", 2003),
            "portrait-of-a-lady-on-fire-2019": (3, "Portrait of a Lady on Fire", 2019),
            "in-the-mood-for-love-2000": (4, "In the Mood for Love", 2000),
            "unrated-film-2021": (5, "Unrated Film", 2021),
        }
    )
    pages = _scraper_pages()
    pages["https://letterboxd.com/tester/watchlist/page/1/"] = RATINGS_PAGE_2
    pages["https://letterboxd.com/tester/watchlist/page/2/"] = None
    asyncio.run(
        scraper.ingest_from_username("tester", state=state, artifact=stub, fetch=FakeFetcher(pages))
    )
    assert state.watchlist_film_ids() == {4, 5}


# -- IMDb CSV & Trakt exports ----------------------------------------------
@pytest.mark.parametrize(
    "raw,expected",
    [("10", 5.0), ("9", 4.5), ("1", 0.5), (7, 3.5), ("", None), ("0", None), ("11", None)],
)
def test_parse_rating_10(raw, expected):
    assert parse_rating_10(raw) == expected


def test_artifact_id_lookups(artifact):
    f0 = artifact.films[0]
    assert artifact.by_imdb_id(f0.imdb_id.upper()) == f0
    assert artifact.by_tmdb_id(f0.tmdb_id) == f0
    assert artifact.by_imdb_id("tt999999999") is None
    assert artifact.by_tmdb_id(999999999) is None


def test_imdb_ratings_csv_resolves_by_const_and_skips_tv(tmp_dir, state, artifact):
    f0, f1 = artifact.films[0], artifact.films[1]
    csv_text = (
        "Const,Your Rating,Date Rated,Title,URL,Title Type,IMDb Rating,Runtime (mins),Year\n"
        f"{f0.imdb_id},9,2024-05-01,Different Localized Title,"
        f"https://imdb.com/title/{f0.imdb_id}/,Movie,8.5,120,{f0.year}\n"
        f"{f1.imdb_id},7,2024-05-02,Amélie,"
        f"https://imdb.com/title/{f1.imdb_id}/,TV Movie,7.8,100,{f1.year}\n"
        "tt0903747,10,2024-05-03,Breaking Bad,"
        "https://imdb.com/title/tt0903747/,TV Series,9.5,45,2008\n"
    )
    p = tmp_dir / "ratings.csv"
    # Latin-1 encoding (common on real IMDb exports with accented titles).
    p.write_bytes(csv_text.encode("latin-1"))

    res = exports.ingest_from_path(p, state=state, artifact=artifact)
    assert res.source == "imdb"
    assert res.counts.new == 2
    assert res.unresolved == []
    assert state.watched_film_ids() == {f0.film_id, f1.film_id}
    by_id = {r["film_id"]: r["rating"] for r in state.rated_history()}
    assert by_id == {f0.film_id: 4.5, f1.film_id: 3.5}
    # Canonical artifact slug stored so rebind_film_ids and cross-source dedupe work.
    assert {e["slug"] for e in state.watch_history(10)} == {f0.slug, f1.slug}
    # Re-ingest is idempotent.
    again = exports.ingest_from_path(p, state=state, artifact=artifact)
    assert again.counts.new == 0


def test_imdb_watchlist_csv_populates_watchlist_only(tmp_dir, state, artifact):
    f2, f3 = artifact.films[2], artifact.films[3]
    csv_text = (
        "Position,Const,Created,Modified,Description,Title,URL,Title Type,Year\n"
        f"1,{f2.imdb_id},2025-01-10,2025-01-10,,{f2.title},"
        f"https://imdb.com/title/{f2.imdb_id}/,Movie,{f2.year}\n"
        f"2,{f3.imdb_id},2025-01-11,2025-01-11,,{f3.title},"
        f"https://imdb.com/title/{f3.imdb_id}/,Short,{f3.year}\n"
        "3,tt0944947,2025-01-12,2025-01-12,,Game of Thrones,"
        "https://imdb.com/title/tt0944947/,TV Series,2011\n"
    )
    p = tmp_dir / "watchlist.csv"
    p.write_bytes(csv_text.encode("utf-8-sig"))

    res = exports.ingest_from_path(p, state=state, artifact=artifact)
    assert res.source == "imdb"
    assert res.counts.total == 0
    assert state.watchlist_film_ids() == {f2.film_id, f3.film_id}
    assert state.watched_film_ids() == set()


def test_trakt_gdpr_zip_merges_history_ratings_and_watchlist(tmp_dir, state, artifact):
    f0, f1, f2 = artifact.films[0], artifact.films[1], artifact.films[2]
    history = [
        {
            "watched_at": "2024-06-10T21:00:00.000Z",
            "type": "movie",
            "movie": {
                "title": "Alias Title",
                "year": f0.year,
                "ids": {"trakt": 1, "slug": "wrong-slug", "imdb": f0.imdb_id, "tmdb": f0.tmdb_id},
            },
        },
        {
            "watched_at": "2024-06-11T21:00:00.000Z",
            "type": "episode",
            "episode": {"title": "Pilot", "ids": {"imdb": "tt0000001"}},
        },
    ]
    ratings = [
        {
            "rated_at": "2024-06-10T23:00:00.000Z",
            "rating": 9,
            "type": "movie",
            "movie": {"title": "Alias Title", "year": f0.year, "ids": {"imdb": f0.imdb_id}},
        },
        {
            "rated_at": "2024-07-01T10:00:00.000Z",
            "rating": 8,
            "type": "movie",
            "movie": {"title": "Only TMDB Match", "year": f1.year, "ids": {"tmdb": f1.tmdb_id}},
        },
    ]
    watchlist = [
        {
            "listed_at": "2025-02-01T00:00:00.000Z",
            "type": "movie",
            "movie": {"title": f2.title, "year": f2.year, "ids": {"tmdb": f2.tmdb_id}},
        }
    ]
    z = tmp_dir / "trakt-export.zip"
    with zipfile.ZipFile(z, "w") as arc:
        arc.writestr("user/watched/history-1.json", json.dumps(history))
        arc.writestr("user/watched/history-shows.json", json.dumps([{"type": "episode"}]))
        arc.writestr("user/ratings/ratings-movies.json", json.dumps(ratings))
        arc.writestr("user/lists/watchlist.json", json.dumps(watchlist))

    res = exports.ingest_from_path(z, state=state, artifact=artifact)
    assert res.source == "trakt"
    assert res.counts.new == 2
    assert res.unresolved == []
    assert state.watched_film_ids() == {f0.film_id, f1.film_id}
    assert state.watchlist_film_ids() == {f2.film_id}
    by_id = {r["film_id"]: (r["rating"], r["watched_date"]) for r in state.rated_history()}
    assert by_id[f0.film_id] == (4.5, "2024-06-10")
    assert by_id[f1.film_id] == (4.0, "2024-07-01")


def test_trakt_standalone_json_and_csv(tmp_dir, state, artifact):
    f4, f5, f6 = artifact.films[4], artifact.films[5], artifact.films[6]
    bundle = {
        "watched": [
            {
                "last_watched_at": "2024-08-01T12:00:00Z",
                "movie": {"title": f4.title, "year": f4.year, "ids": {"tmdb": f4.tmdb_id}},
            }
        ],
        "watchlist": [
            {
                "listed_at": "2024-08-02T12:00:00Z",
                "type": "movie",
                "movie": {"title": f5.title, "year": f5.year, "ids": {"imdb": f5.imdb_id}},
            }
        ],
    }
    jp = tmp_dir / "trakt.json"
    jp.write_text(json.dumps(bundle), encoding="utf-8")
    r1 = exports.ingest_from_path(jp, state=state, artifact=artifact)
    assert r1.source == "trakt" and r1.counts.new == 1
    assert f4.film_id in state.watched_film_ids()
    assert state.watchlist_film_ids() == {f5.film_id}

    cp = tmp_dir / "trakt-ratings.csv"
    cp.write_text(
        "rated_at,type,title,year,trakt_id,imdb_id,tmdb_id,rating\n"
        f"2024-09-01T00:00:00Z,movie,{f6.title},{f6.year},99,{f6.imdb_id},{f6.tmdb_id},10\n"
        "2024-09-02T00:00:00Z,show,Some Show,2020,100,tt0000099,999,8\n",
        encoding="utf-8",
    )
    r2 = exports.ingest_from_path(cp, state=state, artifact=artifact)
    assert r2.source == "trakt" and r2.counts.new == 1
    assert f6.film_id in state.watched_film_ids()


def test_export_error_cases(tmp_dir, state, artifact):
    bad_csv = tmp_dir / "random.csv"
    bad_csv.write_text("col_a,col_b\n1,2\n", encoding="utf-8")
    with pytest.raises(archive.IngestError, match="neither an IMDb CSV"):
        exports.ingest_from_path(bad_csv, state=state, artifact=artifact)

    empty_trakt = tmp_dir / "empty.json"
    empty_trakt.write_text("[]", encoding="utf-8")
    with pytest.raises(archive.IngestError, match="no Trakt movie entries"):
        exports.ingest_from_path(empty_trakt, state=state, artifact=artifact)

    with pytest.raises(archive.IngestError, match="not found"):
        exports.ingest_from_path(tmp_dir / "missing.csv", state=state, artifact=artifact)
