"""Fold new films into a frozen vector index without retraining SVD.

Shared by two callers:
  1. Weekly delta build (`python -m reelith.prep foldin`) -> writes compact `delta.parquet`.
  2. Live TMDB `/discover` scoring inside `query_embedding_space(live_discover=True)`.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from reelith.artifact import Artifact, slug_film_id
from reelith.ingest.models import slug_from_name
from reelith.oov import MIN_PROXIES, FilmMeta, TmdbClient, proxy_score

MAX_COLLAB_NEIGHBORS = 15
MAX_META_PROXIES = 5
MAX_CAST = 5


def _bundle_year(bundle: dict) -> int | None:
    rel = str(bundle.get("release_date") or "")
    return int(rel[:4]) if len(rel) >= 4 and rel[:4].isdigit() else None


def _bundle_film_dict(bundle: dict) -> dict | None:
    tmdb_id = bundle.get("id")
    title = str(bundle.get("title") or "").strip()
    if not title or tmdb_id is None:
        return None
    year = _bundle_year(bundle)
    slug = slug_from_name(title, year) or f"tmdb-{int(tmdb_id)}"
    credits = bundle.get("credits") or {}
    director = next(
        (c.get("name") for c in (credits.get("crew") or []) if c.get("job") == "Director"),
        None,
    )
    cast = [
        str(c.get("name")).strip()
        for c in (credits.get("cast") or [])[:MAX_CAST]
        if c.get("name")
    ]
    genres = [
        str(g.get("name")).strip()
        for g in (bundle.get("genres") or [])
        if isinstance(g, dict) and g.get("name")
    ]
    ext = bundle.get("external_ids") or {}
    imdb_raw = bundle.get("imdb_id") or ext.get("imdb_id")
    imdb_id = str(imdb_raw).strip() if imdb_raw and str(imdb_raw).strip().startswith("tt") else None
    runtime = bundle.get("runtime")
    runtime_minutes = int(runtime) if isinstance(runtime, int) and runtime > 0 else None
    votes = bundle.get("vote_count")
    rating_count = int(votes) if isinstance(votes, int) and votes > 0 else None
    return {
        "film_id": slug_film_id(slug),
        "slug": slug,
        "title": title,
        "year": year,
        "runtime_minutes": runtime_minutes,
        "director": director,
        "genres": genres,
        "themes": [],
        "imdb_id": imdb_id,
        "rating_count": rating_count,
        "cast": cast,
        "tmdb_id": int(tmdb_id),
    }


def _neighbor_rows(bundle: dict, artifact: Artifact) -> list[tuple[int, float]]:
    """Match TMDB recommendations (weight 2.0) and similar films (weight 1.0) into `artifact`."""
    seen: set[int] = set()
    out: list[tuple[int, float]] = []
    for key, weight in (("recommendations", 2.0), ("similar", 1.0)):
        results = (bundle.get(key) or {}).get("results") or []
        for item in results:
            if not isinstance(item, dict):
                continue
            nid = item.get("id")
            film = artifact.by_tmdb_id(int(nid)) if nid is not None else None
            if film is None:
                title = str(item.get("title") or "").strip()
                rel = str(item.get("release_date") or "")
                yr = int(rel[:4]) if len(rel) >= 4 and rel[:4].isdigit() else None
                if title:
                    film = artifact.by_title(title, yr)
            if film is None or film.row in seen:
                continue
            seen.add(film.row)
            out.append((film.row, weight))
            if len(out) >= MAX_COLLAB_NEIGHBORS:
                return out
    return out


def fold_in_bundle(bundle: dict, artifact: Artifact) -> tuple[dict, np.ndarray] | None:
    """Compute a normalized embedding vector in `artifact`'s space for one TMDB movie bundle.

    Prefers collaborative TMDB neighbors (`recommendations` + `similar` matched by `tmdb_id`),
    falling back to metadata proxies (`proxy_score`) when fewer than 3 neighbors exist in base.
    """
    film = _bundle_film_dict(bundle)
    if film is None:
        return None

    weighted = _neighbor_rows(bundle, artifact)
    if len(weighted) < MIN_PROXIES:
        meta = FilmMeta(
            title=film["title"],
            year=film["year"],
            director=film["director"],
            genres=tuple(film["genres"]),
        )
        seen = {row for row, _ in weighted}
        scored = []
        for f in artifact.films:
            if f.row in seen:
                continue
            s = proxy_score(f, meta)
            if s > 0:
                scored.append((s, f.row))
        scored.sort(key=lambda x: (-x[0], x[1]))
        needed = max(MAX_META_PROXIES - len(weighted), 0)
        for s, row in scored[:needed]:
            weighted.append((row, min(1.0, s / 2.0)))

    if len(weighted) < MIN_PROXIES:
        return None

    rows = [r for r, _ in weighted]
    weights = np.asarray([w for _, w in weighted], dtype=np.float32)[:, None]
    vec = (artifact.matrix[rows] * weights).sum(axis=0)
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8 or not np.isfinite(norm):
        return None
    return film, (vec / norm).astype("<f4")


def _delta_schema() -> pa.Schema:
    str_list = pa.list_(pa.string())
    return pa.schema(
        [
            ("film_id", pa.int64()),
            ("slug", pa.string()),
            ("title", pa.string()),
            ("year", pa.int64()),
            ("runtime_minutes", pa.int64()),
            ("director", pa.string()),
            ("genres", str_list),
            ("themes", str_list),
            ("imdb_id", pa.string()),
            ("rating_count", pa.int64()),
            ("cast", str_list),
            ("tmdb_id", pa.int64()),
            ("embedding", pa.list_(pa.float32())),
        ]
    )


def write_delta(path: str | Path, films: list[dict], matrix: np.ndarray) -> Path:
    """Write folded-in films + embeddings atomically to `delta.parquet`."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    m = np.asarray(matrix, dtype=np.float32)
    if len(films) == 0:
        table = pa.Table.from_pydict({f.name: [] for f in _delta_schema()}, schema=_delta_schema())
    else:
        if m.ndim != 2 or m.shape[0] != len(films):
            raise ValueError(f"{len(films)} delta films but matrix shape {m.shape}")
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        m = (m / norms).astype(np.float32)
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
                "genres": pa.array(
                    [list(f.get("genres") or ()) for f in films], type=pa.list_(pa.string())
                ),
                "themes": pa.array(
                    [list(f.get("themes") or ()) for f in films], type=pa.list_(pa.string())
                ),
                "imdb_id": pa.array([f.get("imdb_id") for f in films], type=pa.string()),
                "rating_count": pa.array([f.get("rating_count") for f in films], type=pa.int64()),
                "cast": pa.array(
                    [list(f.get("cast") or ()) for f in films], type=pa.list_(pa.string())
                ),
                "tmdb_id": pa.array([f.get("tmdb_id") for f in films], type=pa.int64()),
                "embedding": pa.array([row.tolist() for row in m], type=pa.list_(pa.float32())),
            },
            schema=_delta_schema(),
        )
    tmp = dest.with_suffix(dest.suffix + ".part")
    pq.write_table(table, tmp)
    tmp.replace(dest)
    return dest


def read_delta(path: str | Path) -> tuple[list[dict], np.ndarray]:
    """Read a `delta.parquet` into `(film_dicts, float32_matrix)`."""
    table = pq.read_table(path).to_pydict()
    n = len(table.get("film_id") or ())
    if n == 0:
        return [], np.empty((0, 0), dtype=np.float32)
    films = [
        {
            "film_id": int(table["film_id"][i]),
            "slug": table["slug"][i],
            "title": table["title"][i],
            "year": table["year"][i],
            "runtime_minutes": table["runtime_minutes"][i],
            "director": table["director"][i],
            "genres": list(table["genres"][i] or ()),
            "themes": list(table["themes"][i] or ()),
            "imdb_id": table["imdb_id"][i],
            "rating_count": table["rating_count"][i],
            "cast": list(table["cast"][i] or ()),
            "tmdb_id": int(table["tmdb_id"][i]) if table["tmdb_id"][i] is not None else None,
        }
        for i in range(n)
    ]
    mat = np.asarray(table["embedding"], dtype=np.float32)
    return films, mat


def in_artifact(artifact: Artifact, *, tmdb_id: int | None, title: str, year: int | None) -> bool:
    if tmdb_id is not None and artifact.by_tmdb_id(tmdb_id) is not None:
        return True
    slug = slug_from_name(title, year)
    if slug and artifact.by_slug(slug) is not None:
        return True
    return bool(title and artifact.by_title(title, year) is not None)


def build_delta(
    base_dir: str | Path,
    out_path: str | Path,
    *,
    tmdb: TmdbClient,
    since: str | None = None,
    until: str | None = None,
    days: int = 120,
    min_votes: int = 50,
    max_films: int = 500,
    max_pages: int = 25,
    existing: str | Path | None = None,
) -> dict:
    """Discover new releases via TMDB and fold them into `out_path` (`delta.parquet`)."""
    if not tmdb.has_key:
        raise RuntimeError("TMDB_API_KEY is required to build a fold-in delta")

    artifact = Artifact(base_dir, include_delta=False)
    today = date.today()
    start_date = since or (today - timedelta(days=days)).isoformat()
    end_date = until or today.isoformat()

    films: list[dict] = []
    vecs: list[np.ndarray] = []
    seen_tmdb: set[int] = set()
    seen_slugs: set[str] = set()

    prior = Path(existing) if existing else Path(out_path)
    if prior.exists():
        prev_films, prev_mat = read_delta(prior)
        if len(prev_films) and prev_mat.ndim == 2 and prev_mat.shape[1] == artifact.dim:
            for f, v in zip(prev_films, prev_mat, strict=True):
                tid = f.get("tmdb_id")
                if in_artifact(artifact, tmdb_id=tid, title=f["title"], year=f.get("year")):
                    continue
                if tid is not None:
                    seen_tmdb.add(int(tid))
                seen_slugs.add(f["slug"])
                films.append(f)
                vecs.append(v)

    added = skipped = 0
    for page in range(1, max_pages + 1):
        if added >= max_films:
            break
        batch = tmdb.discover_movies(
            release_date_gte=start_date,
            release_date_lte=end_date,
            min_votes=min_votes,
            page=page,
        )
        if not batch:
            break
        for item in batch:
            if added >= max_films:
                break
            tid = item.get("id")
            if tid is None or int(tid) in seen_tmdb:
                continue
            title = str(item.get("title") or "").strip()
            yr = _bundle_year(item)
            if in_artifact(artifact, tmdb_id=int(tid), title=title, year=yr):
                skipped += 1
                continue
            bundle = tmdb.movie_bundle(int(tid))
            if not bundle:
                continue
            folded = fold_in_bundle(bundle, artifact)
            if folded is None:
                skipped += 1
                continue
            film, vec = folded
            if film["slug"] in seen_slugs:
                continue
            seen_tmdb.add(int(tid))
            seen_slugs.add(film["slug"])
            films.append(film)
            vecs.append(vec)
            added += 1

    mat = np.vstack(vecs) if vecs else np.empty((0, artifact.dim), dtype=np.float32)
    write_delta(out_path, films, mat)
    return {
        "out": str(out_path),
        "since": start_date,
        "until": end_date,
        "added": added,
        "total_delta": len(films),
        "skipped": skipped,
    }
