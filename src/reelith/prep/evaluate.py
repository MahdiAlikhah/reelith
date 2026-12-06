"""Do hidden favourites come back? An offline check on the ranking.

    python -m reelith.prep.evaluate --raw data/raw/train.parquet --artifact ~/.reelith/artifact

For each sampled user, hide a fifth of the films they rated 4+, build the centroid
of the rest, and count how many hidden films land in the top k (recall@k). A
most-watched list is scored the same way: beating it is the point.

ponytail: the index was trained on these same users, so the absolute numbers are
optimistic. Compare changes with them; hold users out of the build before quoting
them as quality.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from reelith.artifact import Artifact

LIKED = 4.0
MIN_LIKED = 10
HOLDOUT = 0.2


def evaluate(
    matrix: np.ndarray,
    users: np.ndarray,
    rows: np.ndarray,
    ratings: np.ndarray,
    *,
    k: int = 50,
    sample: int = 500,
    seed: int = 0,
    popularity: np.ndarray | None = None,
    allow_rows: np.ndarray | None = None,
) -> dict:
    """Mean recall@k for the centroid ranking and for a popularity ranking.

    `users`, `rows` and `ratings` are parallel arrays, one entry per rating; `rows`
    indexes into the unit-normalized `matrix`.

    `popularity` is rating count per film row. When omitted it is counted from
    `rows`, which undercounts films the sampled users did not rate; pass the real
    counts to measure head share against the whole catalog.

    `allow_rows` restricts what may be recommended, mirroring a two-tier index
    that stores every film but only returns confident ones.
    """
    rng = np.random.default_rng(seed)
    counts = (
        np.asarray(popularity, dtype=np.float64)
        if popularity is not None
        else np.bincount(rows, minlength=len(matrix)).astype(np.float64)
    )
    order = np.argsort(users, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(users[order])) + 1)
    liked_enough = [g for g in groups if (ratings[g] >= LIKED).sum() >= MIN_LIKED]
    if not liked_enough:
        raise ValueError(f"no user has {MIN_LIKED} ratings of {LIKED} or more")
    picked = rng.permutation(len(liked_enough))[:sample]

    # The head: the top 1% of films by rating count.
    n_head = max(1, len(counts) // 100)
    head = np.zeros(len(counts), dtype=bool)
    head[np.argsort(-counts, kind="stable")[:n_head]] = True

    model, baseline, heads, base_heads, covered, base_covered = [], [], [], [], set(), set()
    for i in picked:
        g = liked_enough[i]
        liked = rng.permutation(rows[g][ratings[g] >= LIKED])
        n_hidden = max(1, int(len(liked) * HOLDOUT))
        hidden, kept = liked[:n_hidden], liked[n_hidden:]
        watched = np.setdiff1d(rows[g], hidden)  # masked, as the server masks them
        for scores, out, hd, cv in (
            (matrix @ matrix[kept].sum(axis=0), model, heads, covered),
            (counts, baseline, base_heads, base_covered),
        ):
            scores = scores.astype(np.float64)  # a copy: counts is reused
            scores[watched] = -np.inf
            if allow_rows is not None:
                allowed = np.zeros(len(scores), dtype=bool)
                allowed[allow_rows] = True
                scores[~allowed] = -np.inf
            top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
            out.append(np.isin(hidden, top).mean())
            hd.append(head[top].mean())
            cv.update(top.tolist())

    return {
        "users": len(model),
        "k": k,
        "recall": float(np.mean(model)),
        "popularity_recall": float(np.mean(baseline)),
        "coverage": len(covered) / len(matrix),
        "popularity_coverage": len(base_covered) / len(matrix),
        "head_share": float(np.mean(heads)),
        "popularity_head_share": float(np.mean(base_heads)),
    }


def load_ratings(raw: Path, artifact: Artifact):
    """(users, rows, ratings) for every rating of a film the index carries.

    Accepts both dataset layouts: v1 uses (`user`, `title`, `rating`) where
    `title` is the slug; v2 uses (`user_id`, `film_slug`, `rating`).
    """
    schema = set(pq.read_schema(raw).names)
    if {"user_id", "film_slug"} <= schema:
        user_col, slug_col = "user_id", "film_slug"
    else:
        user_col, slug_col = "user", "title"
    table = pq.read_table(raw, columns=[user_col, slug_col, "rating"]).combine_chunks()
    slugs = table[slug_col].chunk(0).dictionary_encode()
    lookup = np.array(
        [f.row if (f := artifact.by_slug(s)) else -1 for s in slugs.dictionary.to_pylist()]
    )
    rows = lookup[slugs.indices.to_numpy()]
    known = rows >= 0
    users = table[user_col].to_numpy()[known]
    ratings = table["rating"].to_numpy()[known]
    return users, rows[known], ratings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True, help="ratings parquet")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--users", type=int, default=500)
    parser.add_argument("--json", action="store_true", help="print the metrics as JSON")
    args = parser.parse_args()

    artifact = Artifact(args.artifact.expanduser())
    result = evaluate(
        artifact.matrix,
        *load_ratings(args.raw.expanduser(), artifact),
        k=args.k,
        sample=args.users,
    )
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print(
        f"recall@{result['k']} over {result['users']} users: "
        f"{result['recall']:.3f} (popularity list: {result['popularity_recall']:.3f})"
        f"\ncoverage: {result['coverage']:.4f} "
        f"(popularity: {result['popularity_coverage']:.4f})"
        f"\nhead share: {result['head_share']:.3f} "
        f"(popularity: {result['popularity_head_share']:.3f})"
    )


if __name__ == "__main__":
    main()
