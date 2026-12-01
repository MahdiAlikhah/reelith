"""Dataset fetching and parquet loading.

`huggingface_hub` is imported lazily so the test suite and the MCP server never
need it; only `prep fetch`/`prep build` do.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

RATINGS_FILE = "ratings.parquet"
FILMS_FILE = "films.parquet"


class DatasetError(RuntimeError):
    """The cached parquet is missing or does not have the expected columns."""


def fetch(dataset: str, dest: str | Path) -> Path:
    """Download both parquets into `dest`; no-op if already present."""
    out = Path(dest) / dataset.replace("/", "__")
    out.mkdir(parents=True, exist_ok=True)

    missing = [f for f in (RATINGS_FILE, FILMS_FILE) if not (out / f).exists()]
    if missing:
        try:
            from huggingface_hub import hf_hub_download  # noqa: PLC0415 - optional dep
        except ImportError as e:  # pragma: no cover - environment dependent
            raise DatasetError(
                "huggingface_hub is required for `prep fetch`; install the prep "
                "group: uv sync --group prep"
            ) from e
        for name in missing:
            hf_hub_download(
                repo_id=dataset,
                filename=name,
                repo_type="dataset",
                local_dir=out,
            )
    return out


def _require_columns(path: Path, required: set[str]) -> None:
    got = set(pq.read_schema(path).names)
    missing = required - got
    if missing:
        raise DatasetError(
            f"{path.name} is missing column(s) {sorted(missing)}; "
            f"it has {sorted(got)}. The upstream schema changed — update the "
            "loader (see SPEC §7.4) rather than guessing."
        )


def load_ratings(directory: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(user_ids, film_ids, ratings)` from the ratings parquet."""
    path = Path(directory) / RATINGS_FILE
    _require_columns(path, {"userId", "movieId", "rating"})
    table = pq.read_table(path, columns=["userId", "movieId", "rating"]).to_pydict()
    return (
        np.asarray(table["userId"], dtype=np.int64),
        np.asarray(table["movieId"], dtype=np.int64),
        np.asarray(table["rating"], dtype=np.float64),
    )


def load_films(directory: str | Path) -> list[dict]:
    """Films sidecar records, tolerant of optional metadata columns."""
    path = Path(directory) / FILMS_FILE
    _require_columns(path, {"id", "title"})
    table = pq.read_table(path).to_pydict()
    n = len(table["id"])
    out: list[dict] = []
    for i in range(n):
        out.append(
            {
                "film_id": int(table["id"][i]),
                "slug": _first(table, ("slug", "letterboxd_slug"), i) or str(table["id"][i]),
                "title": table["title"][i],
                "year": _first(table, ("year",), i),
                "runtime_minutes": _first(table, ("runtime", "runtime_minutes"), i),
                "director": _first(table, ("director", "directors"), i),
                "genres": _as_list(_first(table, ("genres",), i)),
                "themes": _as_list(_first(table, ("themes",), i)),
            }
        )
    return out


def _first(table: dict, names: tuple[str, ...], i: int):
    for n in names:
        if n in table:
            return table[n][i]
    return None


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.split("|") if v.strip()]
    return [str(v) for v in value]
