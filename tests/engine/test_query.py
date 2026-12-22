"""Python-facing engine tests: bindings, parity with numpy, 3c sampling properties."""

from __future__ import annotations

import numpy as np
import pytest

from reelith import _engine
from reelith.artifact import Artifact

TOY = "fixtures/toy"


@pytest.fixture(scope="module")
def art() -> Artifact:
    return Artifact(TOY)


@pytest.fixture(scope="module")
def eng(art: Artifact) -> _engine.Engine:
    ranks = [f.hilbert_rank for f in art.films]
    return _engine.Engine(TOY + "/embeddings.bin", art.rows, art.dim, ranks)


def brute_force_topk(art: Artifact, query: np.ndarray, k: int, exclude=()) -> list[int]:
    q = query / np.linalg.norm(query)
    sims = art.matrix @ q
    sims[list(exclude)] = -np.inf
    return np.argsort(-sims)[:k].tolist()


def test_bindings_expose_shape(eng, art):
    assert eng.n_rows == art.rows
    assert eng.dim == art.dim


def test_centroid_matches_numpy(eng, art):
    rows = [0, 5, 9]
    expected = art.matrix[rows].mean(axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(eng.centroid(rows), expected, atol=1e-5)


def test_weighted_centroid_matches_numpy(eng, art):
    rows = [0, 5]
    weights = [3.0, 1.0]
    expected = (art.matrix[rows] * np.array(weights)[:, None]).sum(axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(eng.centroid(rows, weights), expected, atol=1e-5)


def test_signed_weights_summing_to_zero_work(eng, art):
    rows = [0, 100]
    weights = [2.0, -2.0]
    expected = (art.matrix[rows] * np.array(weights)[:, None]).sum(axis=0)
    expected /= np.linalg.norm(expected)
    assert np.allclose(eng.centroid(rows, weights), expected, atol=1e-5)


def test_empty_centroid_raises(eng):
    with pytest.raises(ValueError, match="empty"):
        eng.centroid([])


def test_out_of_range_raises(eng):
    with pytest.raises(ValueError, match="out of range"):
        eng.centroid([99_999])


def test_greedy_matches_brute_force(eng, art):
    rng = np.random.default_rng(0)
    for _ in range(10):
        q = art.matrix[rng.integers(0, art.rows)].copy()
        got = eng.query(q.tolist(), 10, mode="greedy").rows
        assert got == brute_force_topk(art, q, 10)


def test_greedy_honors_exclusions(eng, art):
    q = art.matrix[0].copy()
    excluded = set(brute_force_topk(art, q, 5))
    got = eng.query(q.tolist(), 5, exclude_rows=list(excluded), mode="greedy").rows
    assert not (set(got) & excluded)


def test_greedy_respects_restrict_rows(eng, art):
    restrict = list(range(0, 25))
    q = art.matrix[0].copy()
    got = eng.query(q.tolist(), 5, restrict_rows=restrict, mode="greedy").rows
    assert set(got) <= set(restrict)


def test_sampler_returns_distinct_rows_in_region(eng, art):
    q = art.matrix[7].copy()
    res = eng.query(q.tolist(), 8, m=30, seed=11)
    assert len(res.rows) == len(set(res.rows)) == 8
    assert len(res.scores) == 8


def test_sampler_is_deterministic_under_seed(eng, art):
    q = art.matrix[3].copy()
    a = eng.query(q.tolist(), 6, seed=42).rows
    b = eng.query(q.tolist(), 6, seed=42).rows
    c = eng.query(q.tolist(), 6, seed=43).rows
    assert a == b
    assert a != c


def test_sampler_never_returns_excluded(eng, art):
    q = art.matrix[1].copy()
    res = eng.query(q.tolist(), 10, exclude_rows=[1], seed=5)
    assert 1 not in res.rows


def test_low_temperature_collapses_to_greedy(eng, art):
    """τ→0⁺ must converge on the greedy answer: the 3c collapse property."""
    q = art.matrix[12].copy()
    greedy = eng.query(q.tolist(), 5, mode="greedy").rows
    sampled = eng.query(q.tolist(), 5, temperature=1e-6, m=50, seed=1).rows
    assert len(set(sampled) & set(greedy)) >= 4


def test_uniform_weighting_is_less_peaked_than_score(eng, art):
    q = art.matrix[20].copy()
    greedy = set(eng.query(q.tolist(), 10, mode="greedy").rows)
    uniform_hits = 0
    for seed in range(20):
        uniform_hits += len(
            set(eng.query(q.tolist(), 10, weighting="uniform", m=50, seed=seed).rows) & greedy
        )
    assert uniform_hits < 20 * 10


def test_unknown_mode_rejected(eng, art):
    with pytest.raises(ValueError, match="unknown mode"):
        eng.query(art.matrix[0].tolist(), 3, mode="bogus")


def test_unknown_weighting_rejected(eng, art):
    with pytest.raises(ValueError, match="unknown weighting"):
        eng.query(art.matrix[0].tolist(), 3, weighting="bogus")


def test_impute_matches_centroid(eng, art):
    proxies = [0, 1, 2]
    assert np.allclose(eng.impute(proxies), eng.centroid(proxies), atol=1e-6)


def test_query_latency_target(eng, art):
    """p95 < 20 ms in-kernel on the toy fixture (64-d, 200 rows)."""
    import time

    q = art.matrix[4].copy()
    times = []
    for i in range(50):
        t0 = time.perf_counter()
        eng.query(q.tolist(), 10, m=50, seed=i)
        times.append((time.perf_counter() - t0) * 1000)
    p95 = sorted(times)[int(0.95 * len(times)) - 1]
    assert p95 < 20.0, f"p95 {p95:.2f} ms"
