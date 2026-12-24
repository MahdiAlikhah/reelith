"""Build data-v2 from the 145M Letterboxd ratings + films metadata dataset.

Dataset: `titouann/letterboxd-140M-movies-ratings-2026` (CC BY-NC 4.0)
Files:   `data/films.parquet` (~51 MB) and `data/ratings.parquet` (~0.47 GB)

    python -m reelith.prep fetch-v2
    python -m reelith.prep inspect-v2
    python -m reelith.prep v2 --outdir data/artifacts/v2 --sample-users 5000
    python -m reelith.prep v2 --outdir data/artifacts/v2
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from reelith.artifact import slug_film_id
from reelith.bootstrap import _fetch, default_log
from reelith.prep import sparse_svd
from reelith.prep.export import write_artifact

DATASET_V2 = "titouann/letterboxd-140M-movies-ratings-2026"
V2_FILES = ("data/films.parquet", "data/ratings.parquet")
DEFAULT_RAW_DIR = Path("data/raw/lb145m")
DIM = 64
MIN_RATINGS = 3
MAX_CAST = 5
TRAILING_YEAR_RE = re.compile(r"\s*\(((?:18|19|20)\d{2})\)\s*$")


class SchemaError(RuntimeError):
    """Raised when a v2 parquet file is missing expected columns."""


def _pick_col(schema_names: set[str], candidates: tuple[str, ...], file_label: str) -> str:
    for name in candidates:
        if name in schema_names:
            return name
    raise SchemaError(
        f"{file_label} is missing required column (one of {list(candidates)}); "
        f"actual columns: {sorted(schema_names)}"
    )


def _opt_col(schema_names: set[str], candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        if name in schema_names:
            return name
    return None


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        sep = "|" if "|" in value else ","
        return [part.strip() for part in value.split(sep) if part.strip()]
    out: list[str] = []
    for v in value:
        if isinstance(v, dict):
            v = v.get("name")
        if v is not None and str(v).strip():
            out.append(str(v).strip())
    return out


def _as_int(value) -> int | None:
    if value is None:
        return None
    try:
        n = int(float(value))
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _clean_title_year(title: str | None, year: int | None, slug: str) -> tuple[str, int | None]:
    raw = (title or "").strip()
    m = TRAILING_YEAR_RE.search(raw)
    if m:
        parsed_year = int(m.group(1))
        raw = raw[: m.start()].strip()
        if year is None:
            year = parsed_year
    if not raw:
        raw = " ".join(part.capitalize() for part in slug.replace("-", " ").split())
    return raw, year


def _clean_imdb(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return None
    return text


def fetch_v2(
    dest: str | Path = DEFAULT_RAW_DIR,
    *,
    dataset: str = DATASET_V2,
    log=default_log,
) -> Path:
    """Download films.parquet and ratings.parquet into `dest` (idempotent)."""
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    for remote in V2_FILES:
        local = out / Path(remote).name
        if local.exists() and local.stat().st_size > 0:
            log(f"already present: {local} ({local.stat().st_size / 1e6:.1f} MB)")
            continue
        url = f"https://huggingface.co/datasets/{dataset}/resolve/main/{remote}"
        log(f"downloading {remote} -> {local}")
        _fetch(url, local, log=log)
    return out


def _resolve_raw_files(raw_dir: str | Path) -> tuple[Path, Path]:
    root = Path(raw_dir)
    films_path = root / "films.parquet"
    ratings_path = root / "ratings.parquet"
    for p in (films_path, ratings_path):
        if not p.exists():
            raise FileNotFoundError(f"missing {p}; run `python -m reelith.prep fetch-v2` first")
    return films_path, ratings_path


def load_v2_films(films_path: Path) -> list[dict]:
    """Read and normalize `films.parquet` into sidecar dicts sorted by popularity."""
    schema = set(pq.read_schema(films_path).names)
    slug_col = _pick_col(schema, ("film_slug", "slug"), films_path.name)
    title_col = _pick_col(schema, ("title", "name"), films_path.name)
    year_col = _opt_col(schema, ("year", "release_year"))
    runtime_col = _opt_col(schema, ("runtime_minutes", "runtime"))
    dir_col = _opt_col(schema, ("directors", "director"))
    cast_col = _opt_col(schema, ("actors", "cast"))
    genres_col = _opt_col(schema, ("genres",))
    themes_col = _opt_col(schema, ("themes",))
    imdb_col = _opt_col(schema, ("imdb_id", "imdb"))
    tmdb_col = _opt_col(schema, ("tmdb_id", "tmdb"))
    count_col = _opt_col(schema, ("num_ratings", "rating_count", "ratings_count"))

    cols = [
        c
        for c in (
            slug_col,
            title_col,
            year_col,
            runtime_col,
            dir_col,
            cast_col,
            genres_col,
            themes_col,
            imdb_col,
            tmdb_col,
            count_col,
        )
        if c is not None
    ]
    table = pq.read_table(films_path, columns=cols).to_pydict()
    n = len(table[slug_col])

    by_slug: dict[str, dict] = {}
    for i in range(n):
        raw_slug = table[slug_col][i]
        if not raw_slug:
            continue
        slug = str(raw_slug).strip().lower()
        if not slug:
            continue
        rc = _as_int(table[count_col][i]) if count_col else None
        prev = by_slug.get(slug)
        if prev is not None and (prev["rating_count"] or 0) >= (rc or 0):
            continue
        year = _as_int(table[year_col][i]) if year_col else None
        title, year = _clean_title_year(table[title_col][i], year, slug)
        dirs = _as_list(table[dir_col][i]) if dir_col else []
        by_slug[slug] = {
            "slug": slug,
            "title": title,
            "year": year,
            "runtime_minutes": _as_int(table[runtime_col][i]) if runtime_col else None,
            "director": ", ".join(dirs) if dirs else None,
            "genres": _as_list(table[genres_col][i]) if genres_col else [],
            "themes": _as_list(table[themes_col][i]) if themes_col else [],
            "imdb_id": _clean_imdb(table[imdb_col][i]) if imdb_col else None,
            "tmdb_id": _as_int(table[tmdb_col][i]) if tmdb_col else None,
            "rating_count": rc,
            "cast": (_as_list(table[cast_col][i]) if cast_col else [])[:MAX_CAST],
        }

    # Lowest row = most-watched film, which `Artifact.by_title` relies on for ties.
    films = sorted(by_slug.values(), key=lambda f: (-(f["rating_count"] or 0), f["slug"]))
    seen_ids: dict[int, str] = {}
    for f in films:
        fid = slug_film_id(f["slug"])
        if fid in seen_ids:
            raise ValueError(f"film_id hash collision between {seen_ids[fid]!r} and {f['slug']!r}")
        seen_ids[fid] = f["slug"]
        f["film_id"] = fid
    return films


def inspect_v2(raw_dir: str | Path = DEFAULT_RAW_DIR) -> dict:
    """Validate and summarize v2 parquet files before building."""
    films_path, ratings_path = _resolve_raw_files(raw_dir)
    f_schema = pq.read_schema(films_path)
    r_schema = pq.read_schema(ratings_path)

    _pick_col(set(f_schema.names), ("film_slug", "slug"), films_path.name)
    _pick_col(set(f_schema.names), ("title", "name"), films_path.name)
    _pick_col(set(r_schema.names), ("user_id", "user"), ratings_path.name)
    _pick_col(set(r_schema.names), ("film_slug", "slug", "title"), ratings_path.name)
    _pick_col(set(r_schema.names), ("rating",), ratings_path.name)

    films = load_v2_films(films_path)
    raw_film_rows = pq.ParquetFile(films_path).metadata.num_rows
    rating_rows = pq.ParquetFile(ratings_path).metadata.num_rows
    coverage = {
        "year": sum(1 for f in films if f["year"] is not None),
        "runtime_minutes": sum(1 for f in films if f["runtime_minutes"] is not None),
        "director": sum(1 for f in films if f["director"] is not None),
        "genres": sum(1 for f in films if f["genres"]),
        "cast": sum(1 for f in films if f["cast"]),
        "imdb_id": sum(1 for f in films if f["imdb_id"] is not None),
        "tmdb_id": sum(1 for f in films if f["tmdb_id"] is not None),
        "rating_count": sum(1 for f in films if f["rating_count"] is not None),
    }
    return {
        "dataset": DATASET_V2,
        "license": "CC BY-NC 4.0",
        "films_rows": raw_film_rows,
        "unique_films": len(films),
        "duplicate_slugs": raw_film_rows - len(films),
        "ratings_rows": rating_rows,
        "films_columns": {f.name: str(f.type) for f in f_schema},
        "ratings_columns": {f.name: str(f.type) for f in r_schema},
        "coverage": coverage,
    }


def build_v2(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    outdir: str | Path = Path("data/artifacts/v2"),
    *,
    dim: int = DIM,
    min_ratings: int = MIN_RATINGS,
    sample_users: int | None = None,
    max_ratings: int | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """Build a data-v2 artifact using vectorized Arrow loading and sparse SVD."""
    t0 = time.time()
    films_path, ratings_path = _resolve_raw_files(raw_dir)
    films = load_v2_films(films_path)
    if not films:
        raise SchemaError(f"{films_path.name} contains no valid films")
    slug_to_row = {f["slug"]: i for i, f in enumerate(films)}
    if verbose:
        print(f"loaded {len(films):,} films in {time.time() - t0:.1f}s")

    r_schema = set(pq.read_schema(ratings_path).names)
    user_col = _pick_col(r_schema, ("user_id", "user"), ratings_path.name)
    slug_col = _pick_col(r_schema, ("film_slug", "slug", "title"), ratings_path.name)
    rating_col = _pick_col(r_schema, ("rating",), ratings_path.name)

    # Stream one row group at a time: 145M strings exceed Arrow's 2 GB single-chunk
    # offset limit, and converting slugs -> int32 per batch keeps peak RAM low.
    pf = pq.ParquetFile(ratings_path)
    row_parts: list[np.ndarray] = []
    user_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    user_str_map: dict[str, int] = {}
    seen = 0
    for rg in range(pf.num_row_groups):
        if max_ratings is not None and seen >= max_ratings:
            break
        batch = pf.read_row_group(rg, columns=[user_col, slug_col, rating_col])
        if max_ratings is not None and seen + len(batch) > max_ratings:
            batch = batch.slice(0, max_ratings - seen)
        seen += len(batch)

        slug_chunks = []
        for chunk in batch[slug_col].chunks:
            enc = chunk.dictionary_encode()
            lut = np.array(
                [
                    slug_to_row.get(str(s).strip().lower(), -1) if s else -1
                    for s in enc.dictionary.to_pylist()
                ],
                dtype=np.int32,
            )
            slug_chunks.append(lut[enc.indices.to_numpy(zero_copy_only=False)])
        b_rows = np.concatenate(slug_chunks) if len(slug_chunks) > 1 else slug_chunks[0]
        known = b_rows >= 0
        if not known.any():
            continue

        u_col = batch[user_col]
        if u_col.type.equals(batch[rating_col].type) or str(u_col.type).startswith(("int", "uint")):
            b_users = u_col.combine_chunks().to_numpy(zero_copy_only=False)[known].astype(
                np.int64, copy=False
            )
        else:
            u_chunks = []
            for chunk in u_col.chunks:
                enc = chunk.dictionary_encode()
                u_lut = np.array(
                    [
                        user_str_map.setdefault(str(u), len(user_str_map))
                        for u in enc.dictionary.to_pylist()
                    ],
                    dtype=np.int64,
                )
                u_chunks.append(u_lut[enc.indices.to_numpy(zero_copy_only=False)])
            b_users = (np.concatenate(u_chunks) if len(u_chunks) > 1 else u_chunks[0])[known]

        b_vals = (
            batch[rating_col]
            .combine_chunks()
            .to_numpy(zero_copy_only=False)[known]
            .astype(np.float32, copy=False)
        )
        row_parts.append(b_rows[known])
        user_parts.append(b_users)
        val_parts.append(b_vals)

    if not row_parts:
        raise SchemaError("no ratings matched films.parquet")
    rows = np.concatenate(row_parts)
    u_idx = np.concatenate(user_parts)
    vals = np.concatenate(val_parts)
    del row_parts, user_parts, val_parts

    if sample_users is not None:
        uniq_u = np.unique(u_idx)
        if sample_users < len(uniq_u):
            picked = np.random.default_rng(seed).choice(uniq_u, size=sample_users, replace=False)
            keep_u = np.isin(u_idx, picked)
            rows, u_idx, vals = rows[keep_u], u_idx[keep_u], vals[keep_u]

    _, u_dense = np.unique(u_idx, return_inverse=True)
    del u_idx
    u_dense = u_dense.astype(np.int32, copy=False)
    n_films = len(films)
    n_users = int(u_dense.max()) + 1 if len(u_dense) else 0
    if n_users == 0:
        raise SchemaError("no ratings matched films.parquet")

    obs_counts = np.bincount(rows, minlength=n_films)
    for i, f in enumerate(films):
        if f["rating_count"] is None:
            f["rating_count"] = int(obs_counts[i])

    active = np.flatnonzero(obs_counts >= min_ratings)
    if len(active) < 2:
        raise SchemaError(f"fewer than 2 films have >= {min_ratings} ratings")

    active_map = np.full(n_films, -1, dtype=np.int32)
    active_map[active] = np.arange(len(active), dtype=np.int32)
    a_rows = active_map[rows]
    in_active = a_rows >= 0
    mat = sparse_svd.sparse_films_by_users(
        a_rows[in_active],
        u_dense[in_active],
        vals[in_active],
        (len(active), n_users),
    )
    del rows, u_dense, vals, a_rows, in_active
    if verbose:
        print(
            f"frame {len(active):,} active / {n_films:,} total films x {n_users:,} users, "
            f"{mat.nnz:,} ratings ({time.time() - t0:.1f}s)"
        )

    active_emb = sparse_svd.embed_films_sparse(mat, dim, seed=seed)
    fallback = active_emb.mean(axis=0)
    norm = float(np.linalg.norm(fallback))
    if norm > 0:
        fallback = (fallback / norm).astype(np.float32)

    matrix = np.broadcast_to(fallback, (n_films, active_emb.shape[1])).copy()
    matrix[active] = active_emb

    meta = {
        "source": DATASET_V2,
        "license": "CC BY-NC 4.0",
        "attribution": "Titouan Mokrani",
        "dim": int(matrix.shape[1]),
        "films": n_films,
        "active_films": int(len(active)),
        "users": n_users,
        "ratings": int(mat.nnz),
        "min_ratings": min_ratings,
        "reduction": "sparse-svd-sqrt",
        "seed": seed,
        "sampled": bool(sample_users is not None or max_ratings is not None),
    }
    write_artifact(outdir, matrix, films, meta=meta)
    if verbose:
        print(f"wrote {outdir} in {time.time() - t0:.1f}s")
    return meta
