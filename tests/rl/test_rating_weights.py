"""History ratings must reach S0; they were being discarded before."""

from __future__ import annotations

import numpy as np

from reelith.rl import history_weights


def test_history_weights_uses_rating_then_liked_then_flat():
    assert history_weights([5.0, 1.0, None, None], [False, False, True, False]) == [
        2.0,
        -0.75,
        1.0,
        0.0,
    ]
    assert history_weights([None, None], [False, False]) == [1.0, 1.0]


def test_rated_history_keeps_one_row_per_film(tmp_dir):
    from reelith.state import StateStore, WatchEvent

    state = StateStore(tmp_dir / "s.db")
    try:
        state.upsert_watch_events(
            [
                # Same film, watched twice: the newer rating must win, not double-count.
                WatchEvent(
                    film_id=7, slug="a", title="A", watched_date="2024-01-01", rating=2.0
                ),
                WatchEvent(
                    film_id=7, slug="a", title="A", watched_date="2024-06-01", rating=5.0
                ),
                WatchEvent(
                    film_id=8,
                    slug="b",
                    title="B",
                    watched_date="2024-03-01",
                    rating=None,
                    liked=True,
                ),
                # Unresolved: cannot anchor a centroid.
                WatchEvent(film_id=None, slug="c", title="C", watched_date="2024-07-01"),
            ]
        )
        history = {h["film_id"]: h for h in state.rated_history()}
        assert set(history) == {7, 8}
        assert history[7]["rating"] == 5.0
        assert history[8]["liked"] is True
    finally:
        state.close()


def test_ratings_change_the_policy_centroid(tmp_dir):
    """A 5-star film must pull S0 harder than a 1-star film pulls it away."""
    from reelith.context import build_context
    from reelith.server import _initialize_policy
    from reelith.state import WatchEvent

    ctx = build_context("fixtures/toy", tmp_dir / "p.db")
    try:
        films = ctx.artifact.films
        loved = films[0]
        disliked = films[1]

        def centroid_for(rating_loved, rating_disliked):
            ctx.state._conn.execute("DELETE FROM watch_event")
            ctx.state._conn.commit()
            ctx.state.upsert_watch_events(
                [
                    WatchEvent(
                        film_id=loved.film_id,
                        slug=loved.slug,
                        title=loved.title,
                        watched_date="2024-01-01",
                        rating=rating_loved,
                    ),
                    WatchEvent(
                        film_id=disliked.film_id,
                        slug=disliked.slug,
                        title=disliked.title,
                        watched_date="2024-01-02",
                        rating=rating_disliked,
                    ),
                ]
            )
            assert _initialize_policy(ctx, None) is True
            return np.asarray(ctx.policy.vector)

        favoured = centroid_for(5.0, 1.0)
        reversed_ = centroid_for(1.0, 5.0)

        # The policy vector must move when the ratings swap.
        assert not np.allclose(favoured, reversed_), (
            "ratings had no effect on S0 — they are being discarded again"
        )
        # And it must lean toward whichever film was rated higher.
        love_vec = np.asarray(ctx.artifact.matrix[loved.row], dtype=np.float64)
        hate_vec = np.asarray(ctx.artifact.matrix[disliked.row], dtype=np.float64)
        assert favoured @ love_vec > favoured @ hate_vec
        assert reversed_ @ hate_vec > reversed_ @ love_vec
    finally:
        ctx.close()


def test_least_misery_beats_polarizing_average():
    from reelith.rl import least_misery_score

    # Person A loves dim 0, Person B loves dim 1; mutual overlap sits along (1, 1).
    p_a = np.array([1.0, 0.0, 0.0])
    p_b = np.array([0.0, 1.0, 0.0])
    polarizing = np.array([0.92, -0.39, 0.0])  # A loves it, B dislikes it
    overlap = np.array([0.7071, 0.7071, 0.0])  # Both enjoy it

    combined, per_person = least_misery_score(np.vstack([polarizing, overlap]), [p_a, p_b])
    assert per_person.shape == (2, 2)
    assert combined[1] > combined[0] + 0.5
