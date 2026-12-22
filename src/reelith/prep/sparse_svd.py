"""Sparse, correctly-centered factorization for film embeddings.

The dense path this replaces built a films x users matrix of zeros and then
subtracted a row mean computed over those zeros. With 0.57% density that makes
every unrated cell `-mean`, and the constant block dominates the leading singular
directions: the geometry ends up encoding *who rated a film*, not what they
thought of it.

Here the matrix stays sparse, unobserved entries stay zero (meaning "missing"),
and centering happens per user over the films that user actually rated.
"""

from __future__ import annotations

import numpy as np


def sparse_films_by_users(
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    shape: tuple[int, int],
):
    """CSR (films x users) from COO triplets.

    scipy is imported here, not at module level: the server never builds
    artifacts and must not need the `prep` dependency group on its import path.
    """
    from scipy.sparse import csr_matrix

    return csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=shape,
        dtype=np.float32,
    )


def _center_per_user(matrix):
    """Subtract each user's mean rating from their observed entries only.

    `matrix` is films x users. CSC puts users on `indptr`, which is what makes
    the per-user repeat cheap; unobserved entries stay zero, so they contribute
    nothing to the factorization instead of a large negative constant.
    """
    csc = matrix.tocsc()
    counts = np.diff(csc.indptr)
    sums = np.asarray(csc.sum(axis=0, dtype=np.float64)).ravel()
    means = sums / np.maximum(counts, 1.0)
    csc.data = csc.data - np.repeat(means, counts)
    return csc.tocsr()


def embed_films_sparse(
    films_by_users,
    dim: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Unit-norm film vectors from a sparse films x users rating matrix.

    Uses the truncated SVD of the user-centered matrix. `svds` needs
    `dim < min(shape)`, which holds for every real index (64 vs 159k films).
    """
    from scipy.sparse.linalg import svds

    centered = _center_per_user(films_by_users.tocsr())
    k = min(dim, min(centered.shape) - 1)
    if k < 1:
        raise ValueError(f"cannot factorize a {centered.shape} matrix to {dim} dims")

    u, s, _ = svds(centered, k=k, random_state=seed)
    # svds returns ascending singular values; keep the largest first.
    # sqrt(s) dampens leading axes: +11% held-out recall, +58% coverage (docs/QUALITY.md).
    order = np.argsort(-s)
    embedding = u[:, order] * np.sqrt(s[order])

    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (embedding / norms).astype(np.float32)
