from __future__ import annotations

import numpy as np
import pytest

from reelith.state import FeedbackEvent, StateStore, WatchEvent


@pytest.fixture
def store(tmp_dir):
    with StateStore(tmp_dir / "state.db") as s:
        yield s


def ev(slug="film-a", **kw):
    kw.setdefault("film_id", 1)
    kw.setdefault("title", slug.title())
    return WatchEvent(slug=slug, **kw)


def test_reingest_is_idempotent(store):
    events = [ev("a", watched_date="2024-01-01", rating=4.0), ev("b")]
    first = store.upsert_watch_events(events)
    second = store.upsert_watch_events(events)
    assert (first.total, first.new) == (2, 2)
    assert (second.total, second.new) == (2, 0)


def test_null_date_rows_do_not_duplicate(store):
    store.upsert_watch_events([ev("x", rating=3.5)])
    assert store.upsert_watch_events([ev("x", rating=3.5)]).new == 0


def test_ratings_only_films_are_masked(store):
    # Regression: the legacy split tables let ratings-only films escape masking.
    store.upsert_watch_events([ev("rated-only", film_id=7, rating=5.0)])
    assert 7 in store.watched_film_ids()


def test_unresolved_events_are_not_masked(store):
    store.upsert_watch_events([ev("unknown", film_id=None)])
    assert store.watched_film_ids() == set()


def test_add_to_history_masks(store):
    store.add_to_history(42, "seen-it", "Seen It")
    assert 42 in store.watched_film_ids()


def test_feedback_and_policy_roundtrip(store):
    fid = store.append_feedback(FeedbackEvent(film_id=5, feedback_type="accept", reward=1.0))
    assert fid == 1
    vec = np.array([0.5, 0.5, 0.70710678])
    store.set_policy_vector(vec, temp=0.07, updates=1)
    assert np.allclose(store.policy_vector(), vec)
    store.set_policy_vector(vec * 0, temp=0.03, updates=2)
    assert store.policy_vector() is not None


def test_policy_vector_is_none_before_first_update(store):
    assert store.policy_vector() is None


def test_state_survives_reopen(tmp_dir):
    path = tmp_dir / "state.db"
    with StateStore(path) as s:
        s.upsert_watch_events([ev("persist", film_id=3)])
        s.set_policy_vector(np.array([1.0, 0.0]), temp=0.1, updates=1)
    with StateStore(path) as s:
        assert 3 in s.watched_film_ids()
        assert s.policy_vector() is not None


def test_unresolved_recording_increments(store):
    store.record_unresolved("missing", "Missing", 1999)
    store.record_unresolved("missing", "Missing", 1999)
    with store._lock:
        row = store._conn.execute(
            "SELECT seen_count FROM unresolved_film WHERE slug='missing'"
        ).fetchone()
    assert row["seen_count"] == 2


def test_schema_version_mismatch_raises_and_releases_handle(tmp_dir):
    path = tmp_dir / "state.db"
    with StateStore(path):
        pass
    import sqlite3

    conn = sqlite3.connect(path)
    conn.execute("UPDATE schema_version SET version=99")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="schema"):
        StateStore(path)
    # The failed open must not hold the file: it has to be deletable.
    path.unlink()
    assert not path.exists()


def test_rebind_film_ids_remaps_by_slug_and_is_idempotent(store):
    store.upsert_watch_events(
        [
            ev("film-a", film_id=10),
            ev("film-gone", film_id=20),
            ev("film-unres", film_id=None),
        ]
    )

    class StubArt:
        def by_slug(self, slug):
            mapping = {"film-a": 999, "film-unres": 888}
            return type("F", (), {"film_id": mapping[slug]})() if slug in mapping else None

    rebound, unresolved = store.rebind_film_ids(StubArt())
    assert (rebound, unresolved) == (2, 1)
    assert store.watched_film_ids() == {888, 999}
    # Second run is a no-op.
    assert store.rebind_film_ids(StubArt()) == (0, 1)


def test_watchlist_replaces_and_rebinds_by_slug(store):
    from reelith.state import WatchlistItem

    store.replace_watchlist(
        [
            WatchlistItem(film_id=10, slug="film-a", title="Film A"),
            WatchlistItem(film_id=20, slug="film-b", title="Film B"),
        ]
    )
    assert store.watchlist_film_ids() == {10, 20}

    # Replacing drops removed items cleanly.
    store.replace_watchlist([WatchlistItem(film_id=10, slug="film-a", title="Film A")])
    assert store.watchlist_film_ids() == {10}

    class StubArt:
        def by_slug(self, slug):
            return type("F", (), {"film_id": 777})() if slug == "film-a" else None

    store.rebind_film_ids(StubArt())
    assert store.watchlist_film_ids() == {777}


def test_named_profiles_are_isolated_and_rebind(store):
    import pytest

    from reelith.state import WatchEvent, WatchlistItem, normalize_profile

    store.upsert_watch_events([WatchEvent(film_id=1, slug="mine", title="Mine", rating=5.0)])
    alex = store.for_profile("Alex")
    alex.upsert_watch_events([WatchEvent(film_id=2, slug="theirs", title="Theirs", rating=4.5)])
    alex.replace_watchlist([WatchlistItem(film_id=3, slug="shared", title="Shared")])

    assert store.list_profiles() == ["alex"]
    assert store.watched_film_ids() == {1}
    assert store.watched_film_ids("alex") == {2}
    assert store.watchlist_film_ids() == set()
    assert store.watchlist_film_ids("alex") == {3}
    assert [r["film_id"] for r in store.rated_history("alex")] == [2]

    class StubArt:
        def by_slug(self, slug):
            mapping = {"mine": 101, "theirs": 202, "shared": 303}
            return type("F", (), {"film_id": mapping[slug]})() if slug in mapping else None

    store.rebind_film_ids(StubArt())
    assert store.watched_film_ids("alex") == {202}
    assert store.watchlist_film_ids("alex") == {303}

    with pytest.raises(ValueError, match="invalid profile"):
        normalize_profile("bad name!")
