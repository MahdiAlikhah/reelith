"""Sparse, implicit+explicit factorization for film embeddings.

Unobserved entries stay zero (meaning "not watched"). Observed ratings are
weighted `1 + rating / 5` so the implicit choice to watch carries signal while
higher star ratings pull harder (pure per-user zero-mean centering erased the
watch signal on 145M ratings and lost to a popularity list — see docs/QUALITY.md).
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


def _weight_observed(matrix):
    """Map observed ratings to `1 + r/5` (1.1..2.0); unobserved cells stay 0."""
    weighted = matrix.tocsr(copy=True)
    weighted.data = (1.0 + weighted.data / 5.0).astype(np.float32)
    return weighted


def embed_films_sparse(
    films_by_users,
    dim: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Unit-norm film vectors from a sparse films x users rating matrix.

    Uses truncated SVD of the confidence-weighted matrix (`1 + r/5` on observed
    entries) with `sqrt(s)` singular scaling.
    """
    from scipy.sparse.linalg import svds

    weighted = _weight_observed(films_by_users)
    k = min(dim, min(weighted.shape) - 1)
    if k < 1:
        raise ValueError(f"cannot factorize a {weighted.shape} matrix to {dim} dims")

    u, s, _ = svds(weighted, k=k, random_state=seed)
    # svds returns ascending singular values; keep the largest first.
    # sqrt(s) dampens leading axes: higher held-out recall and coverage (docs/QUALITY.md).
    order = np.argsort(-s)
    embedding = u[:, order] * np.sqrt(s[order])

    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (embedding / norms).astype(np.float32)
