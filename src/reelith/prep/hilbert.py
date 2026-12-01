"""Hilbert indexing: turn a 64-d embedding into a 1-D sort key.

Approved V1 quantization (decision 3c): one bit per dimension via a per-dimension
median threshold, then a reflected Gray code over that d-bit vertex. On a
hypercube with one bit per axis the Hilbert order *is* the reflected Gray code,
so `h = b ^ (b >> 1)` is the exact curve rather than an approximation.
"""

from __future__ import annotations

import numpy as np

MAX_DIM = 64


def hilbert_keys(matrix: np.ndarray) -> np.ndarray:
    """Curve key per row; larger key sorts later along the Hilbert curve."""
    m = np.asarray(matrix)
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got shape {m.shape}")
    if m.shape[1] > MAX_DIM:
        raise ValueError(
            f"hilbert_keys packs 1 bit per dimension into a u64, so dim must be "
            f"<= {MAX_DIM}; got {m.shape[1]}"
        )

    thresholds = np.median(m, axis=0)
    bits = m >= thresholds
    # dim 0 is the most significant bit so the key is stable under column order.
    shifts = np.arange(m.shape[1] - 1, -1, -1, dtype=np.uint64)
    vertex = (bits.astype(np.uint64) << shifts).sum(axis=1, dtype=np.uint64)
    return vertex ^ (vertex >> np.uint64(1))


def hilbert_ranks(matrix: np.ndarray) -> np.ndarray:
    """Unique 0..N-1 positions along the curve; ties break by row order."""
    keys = hilbert_keys(matrix)
    order = np.argsort(keys, kind="stable")
    ranks = np.empty(len(keys), dtype=np.int64)
    ranks[order] = np.arange(len(keys))
    return ranks
