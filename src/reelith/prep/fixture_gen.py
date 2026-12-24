"""Deterministic synthetic artifact for tests: clustered vectors, fake films."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reelith.prep.export import write_artifact

N_CLUSTERS = 8
PER_CLUSTER = 25
DIM = 64
SEED = 20261130


def build_fixture(outdir: str | Path) -> Path:
    """Create `fixtures/toy`: clustered unit vectors, stable across runs."""
    rng = np.random.default_rng(SEED)
    centers = rng.normal(size=(N_CLUSTERS, DIM)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)

    matrix = np.zeros((N_CLUSTERS * PER_CLUSTER, DIM), dtype=np.float32)
    films: list[dict] = []
    directors = ["Ridley Scott", "Agnes Varda", "Wong Kar-wai", "Bong Joon-ho"]
    genres = [["sci-fi", "thriller"], ["drama"], ["romance", "drama"], ["comedy", "drama"]]
    for c in range(N_CLUSTERS):
        for j in range(PER_CLUSTER):
            idx = c * PER_CLUSTER + j
            matrix[idx] = centers[c] + 0.08 * rng.normal(size=DIM).astype(np.float32)
            films.append(
                {
                    "film_id": 1000 + idx,
                    "slug": f"toy-film-{idx:03d}",
                    "title": f"Toy Film {idx:03d}",
                    "year": 1950 + (idx % 70),
                    "runtime_minutes": 80 + (idx % 60),
                    "director": directors[c % len(directors)],
                    "genres": genres[c % len(genres)],
                    "themes": [f"cluster-{c}"],
                    "imdb_id": f"tt{1000000 + idx}",
                    "tmdb_id": 50000 + idx,
                    "rating_count": 100 + idx,
                    "cast": [f"Actor {c}A", f"Actor {c}B"],
                }
            )

    return write_artifact(
        outdir,
        matrix,
        films,
        meta={
            "dataset": "synthetic-toy",
            "seed": SEED,
            "dim": DIM,
            "clusters": N_CLUSTERS,
            "per_cluster": PER_CLUSTER,
            "note": "deterministic test fixture; not real film data",
        },
    )
