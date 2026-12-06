"""Build a real artifact from the Letterboxd ratings dataset.

`titouann/letterboxd-10m-movies-ratings-2025` carries (user, movie_id, title,
rating) where `title` is the Letterboxd slug — the same key the ingest path
produces — so watched history resolves without any title matching heuristics.

    python -m reelith.prep letterboxd --raw data/raw/lb10m/train.parquet \
        --outdir data/artifacts/lb10m

The dataset ships no year/director/genre metadata, so the sidecar carries the
slug as title and leaves those columns null. That is enough for the vector
query, the watched mask, and slug resolution; filters that need `year` return
no rows until a metadata join is added.

The ratings matrix is 0.57% dense (10.4M ratings over 6,519 users and 281k films),
so it is built sparse and centered per user over observed ratings only.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from reelith.prep import sparse_svd
from reelith.prep.export import write_artifact

DIM = 64
# Films with fewer ratings than this get an unreliable embedding; they still get
# a vector (so they can be returned) but it is close to noise.
MIN_RATINGS = 3


def _slug_to_display(slug: str) -> str:
    """`the-further-mis-adventures-of-cliff-booth` -> `The Further Mis Adventures...`"""
    return " ".join(part.capitalize() for part in slug.replace("-", " ").split())


YEAR_SUFFIX = re.compile(r"-((?:19|20)\d{2})$")


def slug_year(slug: str) -> int | None:
    """Letterboxd only disambiguates same-title films with a year suffix.

    So `parasite-2019` is 2019, but plain `parasite` carries no year at all.
    Better than nothing for the year filters, and never a guess.
    """
    m = YEAR_SUFFIX.search(slug)
    return int(m.group(1)) if m else None


def build_letterboxd(
    raw: str | Path,
    outdir: str | Path,
    *,
    dim: int = DIM,
    min_ratings: int = MIN_RATINGS,
    max_films: int | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    t0 = time.time()
    raw = Path(raw)
    table = pq.read_table(raw, columns=["user", "movie_id", "title", "rating"]).to_pydict()

    users = np.asarray(table["user"], dtype=np.int64)
    movie_ids = np.asarray(table["movie_id"], dtype=np.int64)
    titles = table["title"]
    ratings = np.asarray(table["rating"], dtype=np.float32)

    if verbose:
        print(f"read {len(ratings):,} ratings in {time.time() - t0:.1f}s")

    # Keep films with enough signal, then re-index users and films densely.
    counts: dict[int, int] = {}
    for mid in movie_ids:
        counts[mid] = counts.get(mid, 0) + 1
    keep_ids = [mid for mid, c in counts.items() if c >= min_ratings]
    keep_ids.sort(key=lambda m: (-counts[m], m))
    if max_films is not None:
        keep_ids = keep_ids[:max_films]
    keep = set(keep_ids)
    if verbose:
        print(f"kept {len(keep_ids):,} films with >= {min_ratings} ratings")

    # slug per kept movie id (the dataset has one slug per id)
    id_to_slug: dict[int, str] = {}
    for mid, slug in zip(movie_ids, titles, strict=True):
        if mid in keep and mid not in id_to_slug:
            id_to_slug[mid] = slug

    film_index = {mid: i for i, mid in enumerate(keep_ids)}
    user_index: dict[int, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for u, mid, r in zip(users, movie_ids, ratings, strict=True):
        fi = film_index.get(mid)
        if fi is None:
            continue
        ui = user_index.setdefault(int(u), len(user_index))
        rows.append(fi)
        cols.append(ui)
        vals.append(float(r))

    n_films = len(keep_ids)
    n_users = len(user_index)
    if verbose:
        print(f"frame {n_films:,} films x {n_users:,} users, {len(vals):,} entries")

    # Sparse, centered per user over observed ratings only. The dense frame that
    # used to live here was 0.57%-dense, so subtracting its row mean turned every
    # unrated cell into a large negative constant and the SVD learned "who rated
    # this" instead of "what they thought".
    mat = sparse_svd.sparse_films_by_users(
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(vals, dtype=np.float32),
        (n_films, n_users),
    )

    if verbose:
        print("factorizing ...")
    embedding = sparse_svd.embed_films_sparse(mat, dim, seed=seed)
    if verbose:
        print(f"embedding {embedding.shape} in {time.time() - t0:.1f}s")

    films = [
        {
            "film_id": int(mid),
            "slug": id_to_slug[mid],
            "title": _slug_to_display(id_to_slug[mid]),
            "year": slug_year(id_to_slug[mid]),
            "runtime_minutes": None,
            "director": None,
            "genres": [],
            "themes": [],
        }
        for mid in keep_ids
    ]

    meta = {
        "source": "letterboxd-10m-movies-ratings-2025",
        "dim": dim,
        "films": n_films,
        "users": n_users,
        "ratings": len(vals),
        "min_ratings": min_ratings,
        "reduction": "randomized-svd",
        "seed": seed,
    }
    write_artifact(outdir, embedding, films, meta=meta)
    if verbose:
        print(f"wrote {outdir} in {time.time() - t0:.1f}s")
    return meta
