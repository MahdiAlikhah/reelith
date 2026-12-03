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
