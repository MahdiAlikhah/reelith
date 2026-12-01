"""Dimensionality reduction from ALS factors to the 64-d embedding space.

UMAP is the spec's choice and gives the best local structure, but it is not
installable in this environment. The fallback is a seeded Gaussian random
projection, which preserves cosine structure well enough to keep neighborhoods
meaningful — the tests assert that property directly.
"""

from __future__ import annotations

import numpy as np

TARGET_DIM = 64


def project(matrix: np.ndarray, out_dim: int = TARGET_DIM, seed: int = 42) -> np.ndarray:
    """Reduce `matrix` to `out_dim` with a seeded random projection.

    Johnson–Lindenstrauss: distances are approximately preserved, so nearby ALS
    factors stay nearby here.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2:
        raise ValueError(f"expected 2-D input, got shape {m.shape}")
    if m.shape[1] == out_dim:
        return m.astype(np.float32)
    rng = np.random.default_rng(seed)
    # Scale by 1/sqrt(out_dim) to keep the projected norms comparable.
    proj = rng.normal(0.0, 1.0 / np.sqrt(out_dim), size=(m.shape[1], out_dim))
    return (m @ proj).astype(np.float32)


def reduce_umap(matrix: np.ndarray, out_dim: int = TARGET_DIM, seed: int = 42) -> np.ndarray:
    """Preferred path: real UMAP when `umap-learn` is installed, else projection."""
    try:
        import umap  # noqa: PLC0415 - optional, heavy, absent offline
    except ImportError:
        return project(matrix, out_dim, seed)
    reducer = umap.UMAP(
        n_components=out_dim,
        n_neighbors=25,
        min_dist=0.1,
        metric="cosine",
        random_state=seed,
    )
    return reducer.fit_transform(np.asarray(matrix, dtype=np.float64)).astype(np.float32)
