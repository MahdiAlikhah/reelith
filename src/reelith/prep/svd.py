"""Truncated SVD for film embeddings, randomized algorithm in numpy.

The spec's reference path is ALS -> UMAP. Neither `implicit` nor `umap-learn` is
installable here (no scipy, no sklearn, no llvmlite), so this builds the same
thing the other way round: the film x user rating matrix already encodes
"people who rated these alike", and its leading singular vectors are the dense
low-rank embedding ALS would approximate. Randomized SVD gets those vectors in
one pass over the matrix instead of per-user least squares.

shortcut: randomized SVD with fixed oversampling and power iterations, tuned for
a few hundred MB; revisit if the frame grows past ~1 GB.
"""

from __future__ import annotations

import numpy as np


def randomized_svd(
    matrix: np.ndarray,
    n_components: int,
    *,
    n_oversample: int = 12,
    n_power_iter: int = 4,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Top singular values/vectors of `matrix` (rows x cols).

    Returns `(u, s)` where `u` is `(rows, n_components)` and `s` its singular
    values, largest first.
    """
    x = np.asarray(matrix, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got {x.shape}")
    rows, cols = x.shape
    k = min(n_components, rows, cols)
    if k < 1:
        raise ValueError("n_components must be positive")

    rng = np.random.default_rng(seed)
    width = min(k + n_oversample, cols, rows)
    omega = rng.standard_normal((cols, width), dtype=np.float32)

    y = x @ omega
    for _ in range(n_power_iter):
        # Re-orthonormalize each pass: without it the power iteration collapses
        # onto the single leading direction and the tail components turn to noise.
        y, _ = np.linalg.qr(y)
        y = x @ (x.T @ y)
    q, _ = np.linalg.qr(y)

    b = q.T @ x
    ub, s, _ = np.linalg.svd(b, full_matrices=False)
    u = q @ ub
    return u[:, :k], s[:k]


def embed_films(
    ratings_matrix: np.ndarray,
    dim: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Film embeddings from a (films x users) rating matrix, unit-normalized.

    Columns are mean-centered per film before factorization so that a film's
    popularity does not masquerade as its character; the singular values weight
    each component so the leading taste axes dominate the geometry.
    """
    x = np.asarray(ratings_matrix, dtype=np.float32)
    centered = x - x.mean(axis=1, keepdims=True)
    u, s = randomized_svd(centered, dim, seed=seed)
    embedding = u * s
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (embedding / norms).astype(np.float32)
