"""Artifact build pipeline: fetch → ALS → reduce → export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reelith.prep import als, fetch, umap_reduce
from reelith.prep.export import write_artifact


def build(dataset: str, outdir: Path, seed: int = 42, factors: int = 128) -> dict:
    """Build embeddings for every film in `dataset` and write the triplet."""
    raw = fetch.fetch(dataset, Path("data/raw"))
    user_ids, film_ids, ratings = fetch.load_ratings(raw)
    films = fetch.load_films(raw)
    if not films:
        raise fetch.DatasetError(f"{raw} has no films")

    # Dense user×film frame over the ids actually present.
    users = {u: i for i, u in enumerate(np.unique(user_ids))}
    movies = {m: i for i, m in enumerate(np.unique(film_ids))}
    present = np.zeros((len(users), len(movies)), dtype=bool)
    stars = np.zeros((len(users), len(movies)), dtype=np.float64)
    rows = np.fromiter((users[u] for u in user_ids), dtype=np.int64, count=len(user_ids))
    cols = np.fromiter((movies[m] for m in film_ids), dtype=np.int64, count=len(film_ids))
    present[rows, cols] = True
    stars[rows, cols] = ratings

    item_factors, _ = als.als_fit(
        present, stars, factors=factors, regularization=0.05, iterations=20, seed=seed
    )

    # Films with no ratings at all have no learned factors; give them the global mean.
    embedding = umap_reduce.reduce_umap(item_factors, out_dim=umap_reduce.TARGET_DIM, seed=seed)

    # Align the matrix rows with the films sidecar order.
    index = {film_id: i for i, film_id in enumerate(movies)}
    matrix = np.zeros((len(films), embedding.shape[1]), dtype=np.float32)
    fallback = embedding.mean(axis=0)
    for i, f in enumerate(films):
        j = index.get(f["film_id"])
        matrix[i] = embedding[j] if j is not None else fallback

    meta = {
        "dataset": dataset,
        "seed": seed,
        "dim": int(matrix.shape[1]),
        "films": len(films),
        "ratings": int(len(ratings)),
        "factors": factors,
        "reduction": "umap" if _has_umap() else "random-projection",
    }
    write_artifact(outdir, matrix, films, meta=meta)
    return meta


def _has_umap() -> bool:
    try:
        import umap  # noqa: F401, PLC0415 - presence check only
    except ImportError:
        return False
    return True
