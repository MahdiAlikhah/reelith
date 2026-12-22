"""The ranking check must tell a useful index from a useless one."""

from __future__ import annotations

import numpy as np

from reelith.prep.evaluate import evaluate


def test_taste_clusters_beat_scrambled_vectors():
    # 200 films in two taste groups; each user likes 20 films from one group.
    rng = np.random.default_rng(1)
    group = np.repeat([0, 1], 100)
    matrix = np.eye(2, dtype=np.float32)[group]
    users = np.repeat(np.arange(40), 20)
    rows = np.concatenate([rng.choice(100, 20, replace=False) + 100 * (u % 2) for u in range(40)])
    ratings = np.full(len(rows), 5.0)

    good = evaluate(matrix, users, rows, ratings, k=80)
    scrambled = evaluate(rng.permutation(matrix), users, rows, ratings, k=80)

    assert good["users"] == 40
    assert good["recall"] > 0.7
    assert good["recall"] > scrambled["recall"] + 0.2


def test_coverage_and_head_share_are_reported():
    rng = np.random.default_rng(2)
    group = np.repeat([0, 1], 100)
    matrix = np.eye(2, dtype=np.float32)[group]
    # Every user likes films from cluster 1 (rows 100..199) only.
    users = np.repeat(np.arange(20), 20)
    rows = np.concatenate([rng.choice(100, 20, replace=False) + 100 for _ in range(20)])
    ratings = np.full(len(rows), 5.0)

    out = evaluate(matrix, users, rows, ratings, k=20)
    assert 0.0 < out["coverage"] <= 1.0
    assert 0.0 <= out["head_share"] <= 1.0

    # Put the head entirely in cluster 0, which no user ever ranks. A correct
    # head-share then reads exactly 0; counting the wrong rows would not.
    counts = np.zeros(200)
    counts[[0, 1]] = 1000.0
    head = evaluate(matrix, users, rows, ratings, k=20, popularity=counts)
    assert head["head_share"] == 0.0


def test_load_ratings_accepts_both_layouts(tmp_dir):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from reelith.artifact import Artifact
    from reelith.prep.evaluate import load_ratings

    art = Artifact("fixtures/toy")
    slug = art.films[0].slug

    v1 = tmp_dir / "v1.parquet"
    pq.write_table(pa.table({"user": [1, 1], "title": [slug, "unknown"], "rating": [4.0, 3.0]}), v1)
    v2 = tmp_dir / "v2.parquet"
    pq.write_table(
        pa.table({"user_id": [1, 1], "film_slug": [slug, "unknown"], "rating": [4.0, 3.0]}), v2
    )

    for path in (v1, v2):
        users, rows, ratings = load_ratings(path, art)
        assert list(users) == [1] and list(ratings) == [4.0]
        assert list(rows) == [art.films[0].row]


def test_evaluate_holdout_splits_users_and_beats_popularity(tmp_dir):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from reelith.prep.evaluate import evaluate_holdout

    rng = np.random.default_rng(7)
    users, mids, ratings = [], [], []
    # Two disjoint taste groups of 30 films; 40 users each rate 20 films in one group.
    for u in range(80):
        base = 0 if u < 40 else 30
        for f in rng.choice(30, 20, replace=False) + base:
            users.append(u)
            mids.append(int(f))
            ratings.append(float(rng.choice([1.0, 4.5, 5.0])))

    raw = tmp_dir / "ratings.parquet"
    pq.write_table(pa.table({"user": users, "movie_id": mids, "rating": ratings}), raw)

    res = evaluate_holdout(raw, dim=8, k=15, sample=20, holdout_frac=0.25, seed=42)
    assert res["train_users"] == 60 and res["test_users"] == 20
    assert res["recall"] > res["popularity_recall"]
