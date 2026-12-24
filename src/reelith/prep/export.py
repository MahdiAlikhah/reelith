"""Write the artifact triplet: embeddings.bin + films.sidecar.parquet + meta.json."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from reelith.artifact import HEADER, MAGIC, VERSION
from reelith.prep.hilbert import hilbert_ranks

SIDECAR_COLUMNS = (
    "film_id",
    "slug",
    "title",
    "year",
    "runtime_minutes",
    "director",
    "genres",
    "themes",
    "imdb_id",
    "rating_count",
    "cast",
    "tmdb_id",
)


def write_artifact(
    directory: str | Path,
    matrix: np.ndarray,
    films: list[dict],
    *,
    meta: dict | None = None,
) -> Path:
    """Write the triplet, normalizing rows to unit length."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)

    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2:
        raise ValueError(f"matrix must be 2-D, got shape {m.shape}")
    if len(films) != m.shape[0]:
        raise ValueError(f"{len(films)} films but matrix has {m.shape[0]} rows")
    if not np.isfinite(m).all():
        raise ValueError("matrix contains NaN or infinite values")

    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    m = (m / norms).astype("<f4")

    ranks = hilbert_ranks(m)
    header = HEADER.pack(MAGIC, VERSION, m.shape[0], m.shape[1])
    (out / "embeddings.bin").write_bytes(header + m.tobytes())

    str_list = pa.list_(pa.string())
    table = pa.table(
        {
            "film_id": pa.array([int(f["film_id"]) for f in films], type=pa.int64()),
            "slug": pa.array([f["slug"] for f in films], type=pa.string()),
            "title": pa.array([f["title"] for f in films], type=pa.string()),
            "year": pa.array([f.get("year") for f in films], type=pa.int64()),
            "runtime_minutes": pa.array(
                [f.get("runtime_minutes") for f in films], type=pa.int64()
            ),
            "director": pa.array([f.get("director") for f in films], type=pa.string()),
            "genres": pa.array([list(f.get("genres") or ()) for f in films], type=str_list),
            "themes": pa.array([list(f.get("themes") or ()) for f in films], type=str_list),
            "hilbert_rank": pa.array(ranks.tolist(), type=pa.int64()),
            "imdb_id": pa.array([f.get("imdb_id") for f in films], type=pa.string()),
            "rating_count": pa.array([f.get("rating_count") for f in films], type=pa.int64()),
            "cast": pa.array([list(f.get("cast") or ()) for f in films], type=str_list),
            "tmdb_id": pa.array([f.get("tmdb_id") for f in films], type=pa.int64()),
        }
    )
    pq.write_table(table, out / "films.sidecar.parquet")

    (out / "meta.json").write_text(
        json.dumps(meta or {}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return out
