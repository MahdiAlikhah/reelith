"""Tests for the RSS ingest path and the recent-watch accessor."""

from __future__ import annotations

import asyncio

import pytest

from reelith.ingest.rss import RssError, parse_rss
from reelith.state import StateStore, WatchEvent

FEED = """<?xml version='1.0' encoding='utf-8'?>
<rss version="2.0" xmlns:letterboxd="https://letterboxd.com">
  <channel>
    <item>
      <title>Parasite, 2019 - &#9733;&#9733;&#9733;&#9733;&#189;</title>
      <link>https://letterboxd.com/someone/film/parasite-2019/</link>
      <letterboxd:watchedDate>2024-03-02</letterboxd:watchedDate>
      <letterboxd:filmTitle>Parasite</letterboxd:filmTitle>
      <letterboxd:filmYear>2019</letterboxd:filmYear>
      <letterboxd:memberRating>4.5</letterboxd:memberRating>
      <letterboxd:memberLike>Yes</letterboxd:memberLike>
    </item>
    <item>
      <title>Unrated thing</title>
      <link>https://letterboxd.com/someone/film/mystery-film/</link>
      <letterboxd:watchedDate>2024-02-01</letterboxd:watchedDate>
      <letterboxd:filmTitle>Mystery Film</letterboxd:filmTitle>
      <letterboxd:filmYear>not-a-year</letterboxd:filmYear>
    </item>
    <item>
      <title>A review without a film link</title>
      <link>https://letterboxd.com/someone/list/best-of-2024/</link>
    </item>
  </channel>
</rss>
"""


def test_parse_rss_reads_film_fields():
    entries = parse_rss(FEED)
    # The list item has no /film/ link, so it is skipped rather than guessed at.
    assert [e.slug for e in entries] == ["parasite-2019", "mystery-film"]
    first = entries[0]
    assert first.title == "Parasite"
    assert first.year == 2019
    assert first.rating == 4.5
    assert first.watched_date == "2024-03-02"
    assert first.liked is True


def test_parse_rss_tolerates_missing_rating_and_bad_year():
    second = parse_rss(FEED)[1]
    assert second.rating is None
    assert second.year is None  # unparseable year is dropped, not invented
    assert second.liked is False


@pytest.mark.parametrize("bad", ["", "<html>not a feed</html>", "<rss><channel>"])
def test_parse_rss_rejects_non_feed(bad):
    with pytest.raises(RssError):
        parse_rss(bad)


def test_parse_rss_raises_on_item_without_title():
    xml = """<rss version="2.0" xmlns:letterboxd="https://letterboxd.com">
      <channel><item>
        <link>https://letterboxd.com/x/film/no-title/</link>
      </item></channel></rss>"""
    with pytest.raises(RssError, match="no film title"):
        parse_rss(xml)


def test_recent_watches_orders_newest_first_and_drops_unresolved(tmp_dir):
    state = StateStore(tmp_dir / "s.db")
    try:
        state.upsert_watch_events(
            [
                WatchEvent(film_id=3, slug="c", title="C", watched_date="2024-01-01"),
                WatchEvent(film_id=1, slug="a", title="A", watched_date="2024-05-01"),
                # No film_id: never a recommendation anchor.
                WatchEvent(film_id=None, slug="x", title="X", watched_date="2024-06-01"),
                WatchEvent(film_id=2, slug="b", title="B", watched_date="2024-03-01"),
            ]
        )
        got = [r["film_id"] for r in state.recent_watches(3)]
        assert got == [1, 2, 3]
        assert all(r["film_id"] is not None for r in state.recent_watches(3))
    finally:
        state.close()


def test_watch_history_keeps_unresolved_films(tmp_dir):
    """A watched film the index never saw is still part of the history."""
    state = StateStore(tmp_dir / "h.db")
    try:
        state.upsert_watch_events(
            [
                WatchEvent(film_id=1, slug="a", title="A", watched_date="2024-05-01", rating=4.0),
                WatchEvent(film_id=None, slug="x", title="X", watched_date="2024-06-01"),
            ]
        )
        rows = state.watch_history(10)
        assert [r["title"] for r in rows] == ["X", "A"]
        assert rows[0]["film_id"] is None
        assert rows[1]["rating"] == 4.0
    finally:
        state.close()


def test_watch_history_honors_limit(tmp_dir):
    state = StateStore(tmp_dir / "l.db")
    try:
        state.upsert_watch_events(
            [
                WatchEvent(film_id=i, slug=f"s{i}", title=f"T{i}", watched_date="2024-01-01")
                for i in range(5)
            ]
        )
        assert len(state.watch_history(2)) == 2
    finally:
        state.close()


def test_rss_ingest_records_its_own_source(tmp_dir, monkeypatch):
    """SPEC §7.7 requires the ingest path on every watch event."""
    from reelith.ingest import rss as rss_mod

    class FakeFetch:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return None

        async def get(self, url):
            return FEED

    state = StateStore(tmp_dir / "r.db")
    try:
        from reelith.artifact import Artifact

        artifact = Artifact("fixtures/toy")
        asyncio.run(
            rss_mod.ingest_from_rss("someone", state=state, artifact=artifact, fetch=FakeFetch())
        )
        with state._lock:
            rows = state._conn.execute("SELECT DISTINCT source FROM watch_event").fetchall()
        assert [r["source"] for r in rows] == ["rss"]
    finally:
        state.close()
