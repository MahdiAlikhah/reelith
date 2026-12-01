"""Tests for the RSS ingest path and the recent-watch accessor."""

from __future__ import annotations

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
