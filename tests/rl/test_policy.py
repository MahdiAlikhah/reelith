"""RL policy tests: S0 init, query blend, bounded updates, temperature decay."""

from __future__ import annotations

import numpy as np
import pytest

from reelith import _engine
from reelith.artifact import Artifact
from reelith.rl import (
    FeedbackType,
    Policy,
    history_weights,
)
from reelith.state import StateStore

TOY = "fixtures/toy"


@pytest.fixture(scope="module")
def art() -> Artifact:
    return Artifact(TOY)


@pytest.fixture(scope="module")
def eng(art) -> _engine.Engine:
    return _engine.Engine(
        TOY + "/embeddings.bin", art.rows, art.dim, [f.hilbert_rank for f in art.films]
    )


@pytest.fixture
def state(tmp_dir):
    with StateStore(tmp_dir / "s.db") as s:
        yield s


@pytest.fixture
def policy(state, art):
    return Policy(art.dim, state)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


# -- initialization --------------------------------------------------------
def test_starts_normalized(policy, art):
    assert policy.vector.shape == (art.dim,)
    assert np.isclose(np.linalg.norm(policy.vector), 1.0)


def test_flat_history_uses_unweighted_centroid(policy, eng, art):
    rows = [0, 1, 2]
    policy.initialize_from_history(rows, eng, None)
    expected = np.asarray(eng.centroid(rows, None))
    assert np.allclose(policy.vector, expected, atol=1e-6)


def test_weighted_history_matches_engine(policy, eng):
    rows = [0, 1]
    weights = [5.0, 1.0]
    policy.initialize_from_history(rows, eng, weights)
    expected = np.asarray(eng.centroid(rows, weights))
    assert np.allclose(policy.vector, expected, atol=1e-6)


def test_empty_history_rejected(policy, eng):
    with pytest.raises(ValueError, match="empty history"):
        policy.initialize_from_history([], eng, None)


def test_weight_length_mismatch_rejected(policy, eng):
    with pytest.raises(ValueError, match="weights for"):
        policy.initialize_from_history([0, 1], eng, [1.0])


def test_history_weights_rule():
    assert history_weights([5.0, 1.0, None, None, 2.5], [False, False, True, False, True]) == [
        2.0,
        -0.75,
        1.0,
        0.0,
        0.5,
    ]
    # Purely unrated/neutral history falls back to flat 1.0 weights.
    assert history_weights([None, 3.0], [False, False]) == [1.0, 1.0]


def test_cancelling_weights_fall_back_to_flat_centroid(policy, eng):
    policy.initialize_from_history([0, 0], eng, [2.0, -2.0])
    assert np.allclose(policy.vector, np.asarray(eng.centroid([0, 0], None)), atol=1e-6)


def test_policy_persists_across_instances(state, art, eng):
    p1 = Policy(art.dim, state)
    p1.initialize_from_history([0, 1], eng, None)
    p2 = Policy(art.dim, state)
    assert np.allclose(p1.vector, p2.vector, atol=1e-9)


def test_policy_counters_and_temperature_survive_restart(state, art):
    p1 = Policy(art.dim, state)
    for row in (0, 1, 2):
        p1.update(row, art.matrix[row], FeedbackType.ACCEPT)
    p1.update(3, art.matrix[3], FeedbackType.REJECT_DISLIKE)

    p2 = Policy(art.dim, state)
    assert p2.update_count == 4
    assert p2.temperature() == pytest.approx(p1.temperature())
    info = p2.update(4, art.matrix[4], FeedbackType.ACCEPT)
    assert info.update_count == 5
    assert info.temperature < p1.temperature()


def test_dim_mismatch_on_load(state, art):
    Policy(art.dim, state).initialize_from_history([0], eng=None) if False else None
    p = Policy(art.dim, state)
    p.update(0, [1.0] + [0.0] * (art.dim - 1), FeedbackType.ACCEPT)
    with pytest.raises(ValueError, match="stored policy"):
        Policy(art.dim + 1, state)


# -- query blend -----------------------------------------------------------
def test_query_is_unit_and_defaults_to_s(policy, art):
    q = policy.build_query([], [])
    assert np.isclose(np.linalg.norm(q), 1.0)
    assert np.allclose(q, policy.vector, atol=1e-5)


def test_query_blends_anchor_and_state(policy, eng, art):
    policy.initialize_from_history([0], eng, None)
    q = policy.build_query([100], [], eng, alpha=0.7)
    assert np.isclose(np.linalg.norm(q), 1.0)
    s = policy.vector
    assert not np.allclose(q, s, atol=1e-3), "alpha<1 should still move toward the anchor"


def test_alpha_one_is_pure_anchor(policy, eng, art):
    q = policy.build_query([100], [], eng, alpha=1.0)
    expected = unit(np.asarray(eng.centroid([100], None)))
    assert np.allclose(q, expected, atol=1e-5)


def test_negatives_push_away(policy, eng):
    policy.initialize_from_history([0], eng, None)
    with_neg = policy.build_query([100], [150], eng, alpha=1.0)
    without_neg = policy.build_query([100], [], eng, alpha=1.0)
    assert not np.allclose(with_neg, without_neg, atol=1e-3)


# -- updates ---------------------------------------------------------------
def test_accept_raises_cosine_and_stays_unit(policy, art):
    before = policy.vector
    action = art.matrix[100].astype(np.float64)
    info = policy.update(100, action, FeedbackType.ACCEPT)
    after = policy.vector
    assert np.isclose(np.linalg.norm(after), 1.0)
    assert np.dot(unit(after), unit(action)) > np.dot(unit(before), unit(action))
    assert info.step_norm <= 0.1 * 2 + 1e-9
    assert info.update_count == 1


def test_accept_step_is_bounded(policy, art):
    before = policy.vector
    # An orthogonal action maximises the potential move.
    action = np.zeros(art.dim)
    action[0] = 1.0
    policy.update(0, action, FeedbackType.ACCEPT)
    assert np.linalg.norm(policy.vector - unit(before)) <= 0.2 + 1e-9


def test_reject_dislike_moves_away(policy, art):
    before = policy.vector
    action = art.matrix[100].astype(np.float64)
    policy.update(100, action, FeedbackType.REJECT_DISLIKE)
    after = policy.vector
    assert np.dot(unit(after), unit(action)) < np.dot(unit(before), unit(action))
    assert np.isclose(np.linalg.norm(after), 1.0)


def test_reject_seen_it_changes_no_vector(policy, art):
    before = policy.vector
    info = policy.update(100, art.matrix[100], FeedbackType.REJECT_SEEN_IT)
    assert np.allclose(policy.vector, before, atol=1e-12)
    assert info.step_norm == 0.0
    assert info.update_count == 1


def test_update_rejects_wrong_dim(policy, art):
    with pytest.raises(ValueError, match="action vector"):
        policy.update(0, [1.0, 0.0], FeedbackType.ACCEPT)


def test_update_rejects_unknown_feedback(policy, art):
    with pytest.raises(ValueError):
        policy.update(0, art.matrix[0], "nonsense")


# -- temperature -----------------------------------------------------------
def test_temperature_starts_hot_and_decays(policy, art):
    temps = [policy.temperature()]
    action = art.matrix[0]
    for _ in range(30):
        policy.update(0, action, FeedbackType.ACCEPT)
        temps.append(policy.temperature())
    assert temps[0] == pytest.approx(0.15)
    assert all(a >= b for a, b in zip(temps, temps[1:], strict=False))
    assert temps[-1] >= 0.03


def test_temperature_floor(policy, art):
    for _ in range(200):
        policy.update(0, art.matrix[0], FeedbackType.ACCEPT)
    assert policy.temperature() == pytest.approx(0.03)


def test_rejects_do_not_lower_temperature(policy, art):
    t0 = policy.temperature()
    policy.update(0, art.matrix[0], FeedbackType.REJECT_DISLIKE)
    assert policy.temperature() == pytest.approx(t0)


# -- integration -----------------------------------------------------------
def test_feedback_shifts_subsequent_rankings(policy, eng, art):
    """Accepting a film must measurably raise its rank on the next query.

    One accept moves s_t by at most eta=0.1 of the step, so the target does not
    teleport into the top-10 from a different cluster; the honest assertion is
    that its rank strictly improves.
    """
    policy.initialize_from_history([0], eng, None)

    target = 100

    def rank_of_target() -> int:
        rows = eng.query(policy.build_query([], []), art.rows, mode="greedy").rows
        return rows.index(target)

    before_rank = rank_of_target()
    policy.update(target, art.matrix[target], FeedbackType.ACCEPT)
    after_rank = rank_of_target()

    assert after_rank < before_rank, f"rank did not improve: {before_rank} -> {after_rank}"
    # And the user vector moved toward the accepted film.
    assert np.dot(policy.vector, unit(art.matrix[target])) > 0


def test_repeated_accepts_pull_the_vector(policy, eng, art):
    """Sustained positive feedback must move s_t meaningfully toward that region."""
    policy.initialize_from_history([0], eng, None)
    target = 100
    before = float(np.dot(policy.vector, unit(art.matrix[target])))
    for _ in range(10):
        policy.update(target, art.matrix[target], FeedbackType.ACCEPT)
    after = float(np.dot(policy.vector, unit(art.matrix[target])))
    assert after > before + 0.2, f"cosine to target barely moved: {before} -> {after}"
