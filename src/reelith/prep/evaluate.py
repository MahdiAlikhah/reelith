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
) -> dict:
    """Mean recall@k for the centroid ranking and for a popularity ranking.

    `users`, `rows` and `ratings` are parallel arrays, one entry per rating; `rows`
    indexes into the unit-normalized `matrix`.
    """
    rng = np.random.default_rng(seed)
    popularity = np.bincount(rows, minlength=len(matrix)).astype(np.float64)
    order = np.argsort(users, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(users[order])) + 1)
    liked_enough = [g for g in groups if (ratings[g] >= LIKED).sum() >= MIN_LIKED]
    if not liked_enough:
        raise ValueError(f"no user has {MIN_LIKED} ratings of {LIKED} or more")
    picked = rng.permutation(len(liked_enough))[:sample]

    model, baseline = [], []
    for i in picked:
        g = liked_enough[i]
        liked = rng.permutation(rows[g][ratings[g] >= LIKED])
        n_hidden = max(1, int(len(liked) * HOLDOUT))
        hidden, kept = liked[:n_hidden], liked[n_hidden:]
        watched = np.setdiff1d(rows[g], hidden)  # masked, as the server masks them
        for scores, out in ((matrix @ matrix[kept].sum(axis=0), model), (popularity, baseline)):
            scores = scores.astype(np.float64)  # a copy: popularity is reused
            scores[watched] = -np.inf
            top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
            out.append(np.isin(hidden, top).mean())

    return {
        "users": len(model),
        "k": k,
        "recall": float(np.mean(model)),
        "popularity_recall": float(np.mean(baseline)),
    }


def load_ratings(raw: Path, artifact: Artifact):
    """(users, rows, ratings) for every rating of a film the index carries."""
    table = pq.read_table(raw, columns=["user", "title", "rating"]).combine_chunks()
    slugs = table["title"].chunk(0).dictionary_encode()
    lookup = np.array(
        [f.row if (f := artifact.by_slug(s)) else -1 for s in slugs.dictionary.to_pylist()]
    )
    rows = lookup[slugs.indices.to_numpy()]
    known = rows >= 0
    users = table["user"].to_numpy()[known]
    ratings = table["rating"].to_numpy()[known]
    return users, rows[known], ratings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, required=True, help="ratings parquet")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--users", type=int, default=500)
    args = parser.parse_args()

    artifact = Artifact(args.artifact.expanduser())
    result = evaluate(
        artifact.matrix,
        *load_ratings(args.raw.expanduser(), artifact),
        k=args.k,
        sample=args.users,
    )
    print(
        f"recall@{result['k']} over {result['users']} users: "
        f"{result['recall']:.3f} (most-watched list: {result['popularity_recall']:.3f})"
    )


if __name__ == "__main__":
    main()
