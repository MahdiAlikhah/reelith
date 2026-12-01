"""Implicit-feedback matrix factorization (ALS), numpy implementation.

`implicit` is the reference implementation the spec names, but it is not
installable in this environment (no network, absent from the cache). This is a
straightforward ALS over the same model — confidence-weighted least squares on
a binarized preference matrix — so the pipeline runs end-to-end offline.

shortcut: single-threaded plain numpy ALS, fine for the 10M dev dataset; swap
in `implicit.als` (same confidence formula) when the full 145M frame is built.
"""

from __future__ import annotations

import numpy as np

# Spec: c = 1 + 40 * rating/5, i.e. 40x confidence weight on a 5-star item.
RATING_SCALE = 40.0


def confidence(rating: np.ndarray) -> np.ndarray:
    """Confidence weight for observed ratings; unobserved entries are 0."""
    return 1.0 + RATING_SCALE * (np.asarray(rating, dtype=np.float64) / 5.0)


def als_fit(
    user_items: np.ndarray,
    ratings: np.ndarray,
    factors: int = 128,
    regularization: float = 0.05,
    iterations: int = 20,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit film factors from a user×film preference matrix.

    `user_items` is boolean (or count) presence; `ratings` holds the star values
    used for confidence. Returns `(film_factors, user_factors)`.
    """
    items = np.asarray(user_items, dtype=bool)
    if items.ndim != 2:
        raise ValueError(f"user_items must be 2-D, got shape {items.shape}")
    if items.shape != ratings.shape:
        raise ValueError(f"shape mismatch: {items.shape} vs {ratings.shape}")
    n_users, n_items = items.shape

    rng = np.random.default_rng(seed)
    user_factors = rng.normal(0.0, 0.01, size=(n_users, factors))
    item_factors = rng.normal(0.0, 0.01, size=(n_items, factors))
    conf = np.where(items, confidence(ratings), 0.0)

    eye = np.eye(factors) * regularization
    for _ in range(iterations):
        # Solve per user: (Yᵀ C_u Y + λI) x_u = Yᵀ C_u p_u
        for u in range(n_users):
            c_u = conf[u]
            if not c_u.any():
                continue
            y = item_factors
            ytcy = y.T @ (c_u[:, None] * y) + eye
            ytcp = y.T @ (c_u * items[u].astype(np.float64))
            user_factors[u] = np.linalg.solve(ytcy, ytcp)

        # Solve per item with roles swapped.
        for i in range(n_items):
            c_i = conf[:, i]
            if not c_i.any():
                continue
            x = user_factors
            xtcx = x.T @ (c_i[:, None] * x) + eye
            xtcp = x.T @ (c_i * items[:, i].astype(np.float64))
            item_factors[i] = np.linalg.solve(xtcx, xtcp)

    return item_factors, user_factors
