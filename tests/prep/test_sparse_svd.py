"""Sparse factorization: unobserved ratings must not be treated as ratings."""

from __future__ import annotations

import numpy as np
import pytest

from reelith.prep import sparse_svd


def _two_taste_groups(group_sizes=(30, 30), users_per_group=40, seed=3):
    """Films in two groups; each user rates only their own group's films."""
    rng = np.random.default_rng(seed)
    n_films = sum(group_sizes)
    n_users = users_per_group * 2
    rows, cols, vals = [], [], []
    for group, size in enumerate(group_sizes):
        start = sum(group_sizes[:group])
        for u in range(users_per_group):
            user = group * users_per_group + u
            picks = rng.choice(size, size // 2, replace=False) + start
            for f in picks:
                rows.append(int(f))
                cols.append(user)
                vals.append(float(rng.choice([1.0, 4.5, 5.0])))
    return (
        np.array(rows),
        np.array(cols),
        np.array(vals),
        (n_films, n_users),
        group_sizes,
    )


def test_groups_are_more_similar_within_than_across():
    rows, cols, vals, shape, (a, _b) = _two_taste_groups()
    mat = sparse_svd.sparse_films_by_users(rows, cols, vals, shape)
    emb = sparse_svd.embed_films_sparse(mat, dim=8, seed=1)

    group_a, group_b = emb[:a], emb[a:]
    within = float((group_a @ group_a.T).mean())
    across = float((group_a @ group_b.T).mean())
    assert within > across, f"taste structure lost: within={within:.3f} across={across:.3f}"


def test_rows_are_unit_length():
    rows, cols, vals, shape, _ = _two_taste_groups()
    emb = sparse_svd.embed_films_sparse(
        sparse_svd.sparse_films_by_users(rows, cols, vals, shape), dim=8
    )
    assert np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)


def test_deterministic_under_seed():
    rows, cols, vals, shape, _ = _two_taste_groups()
    mat = sparse_svd.sparse_films_by_users(rows, cols, vals, shape)
    a = sparse_svd.embed_films_sparse(mat, dim=8, seed=7)
    b = sparse_svd.embed_films_sparse(mat, dim=8, seed=7)
    assert np.allclose(a, b)


def test_unobserved_entries_are_not_centered():
    """The bug this replaces: subtracting a mean over zeros inverts the ranking.

    A film nobody rated highly must not look identical to one everybody rated
    highly, which is what dense row-centering over zeros produces.
    """
    # Film 0: rated 5.0 by user 0. Film 1: rated 1.0 by user 0. Film 2: never rated.
    rows = np.array([0, 1])
    cols = np.array([0, 0])
    vals = np.array([5.0, 1.0])
    mat = sparse_svd.sparse_films_by_users(rows, cols, vals, (3, 3))

    assert mat.nnz == 2, "sparse matrix must not densify"
    centered = sparse_svd._center_per_user(mat)
    # User 0 rated 5.0 and 1.0, so their mean is 3.0: the two observed entries
    # become +2 and -2, and no value is invented for the film nobody rated.
    assert np.allclose(sorted(centered.data), [-2.0, 2.0]), centered.data
    assert np.all(centered.getrow(2).data == 0)


def test_rejects_impossible_dim():
    mat = sparse_svd.sparse_films_by_users(np.array([0]), np.array([0]), np.array([4.0]), (1, 1))
    with pytest.raises(ValueError, match="cannot factorize"):
        sparse_svd.embed_films_sparse(mat, dim=8)
