# Quality baseline

Ranking quality, measured offline. Compare every change against these numbers.

## How to measure

```bash
.venv/Scripts/python.exe -m reelith.prep.evaluate \
    --raw data/raw/lb10m/train.parquet \
    --artifact <artifact-dir> --json
```

Metrics:

| Metric | Meaning |
|---|---|
| `recall` | fraction of a user's hidden 4+ films that land in the top 50 of a centroid of their remaining likes |
| `popularity_recall` | the same, ranked by rating count alone |
| `coverage` | distinct films recommended / catalog size |
| `popularity_coverage` | the same for the popularity list — the floor to beat |
| `head_share` | fraction of top-50 slots taken by the top 1% most-rated films |
| `popularity_head_share` | the same for the popularity list (always 1.0) |

`recall` must beat `popularity_recall`, or the engine is not adding value over
"most watched". `coverage` and `head_share` must be read against their
`popularity_*` counterparts: a popularity list is by construction the least
diverse list possible, so it is the floor, not a neutral reference.

**Caveat (important):** the index was trained on these same users, so the
absolute numbers are optimistic. Use them to compare changes, not to describe
quality to anyone else.

## v1 — the dense build (superseded)

Artifact: `data/artifacts/lb10m` (138,016 films, 64 dims, 10.28M ratings, dense
randomized SVD, seed 42). Dataset: `letterboxd-10m-movies-ratings-2025`.
500 users, k=50.

```
recall            0.1317        popularity_recall     0.1366
coverage          0.0348        popularity_coverage   0.0028
head_share        0.5838        popularity_head_share 1.0000
```

The engine lost to a popularity list. The cause was not popularity bias: the
films x users matrix was 0.57% dense and centered per film **over zeros**, so
unrated cells became a large negative constant and the leading singular
directions encoded *who rated a film* rather than *what they thought of it*.
Measured on this artifact: mean pairwise cosine 0.074, and every film 0.274
away from the global mean on average.

## v2 — sparse, centered per user

Artifact: `data/artifacts/lb10m-s1`, built by the same command with the sparse
path (`prep/sparse_svd.py`): CSC matrix, each user's mean subtracted from their
observed ratings only, truncated SVD. Build takes 17s and does not allocate a
dense frame.

```
recall            0.1778   (+35% vs v1)   popularity_recall     0.1366
coverage          0.0226                   popularity_coverage   0.0028
head_share        0.7609                   popularity_head_share 1.0000
```

**This clears the gate:** recall now beats the popularity list by 30%, where v1
lost by 4%. Geometry improved as expected (mean pairwise cosine 0.074 → 0.005).

`coverage` and `head_share` look worse than v1 but are still far better than a
popularity list: 8x the coverage, and 24% of slots spent outside the head where
the popularity list spends 0%.

## What actually matters: does taste change the list?

Recall is a coarse metric. The complaint behind it was "Fight Club shows up for
everyone", so that was measured directly on the v1 artifact.

For 200 users, comparing recommendation overlap between pairs of users:

| Pair type | Shared films in top-50 |
|---|---|
| most dissimilar taste (Jaccard 0.00) | **0.3%** |
| most similar taste | 17.1% |

2248 distinct films appeared across 200 lists; the single most common
recommendation appeared in 67 of 200 lists.

**The reported bug does not reproduce.** Probes on the v1 artifact:

| Anchors | Top results |
|---|---|
| *Before Sunrise*, *Before Sunset*, *Before Midnight* | Lost In Translation, Y Tu Mama Tambien, In The Mood For Love, Almost Famous, Eternal Sunshine, Punch Drunk Love, The Royal Tenenbaums, Amelie, Frances Ha, Rushmore |
| *Spirited Away*, *My Neighbor Totoro*, *Princess Mononoke* | Kiki's Delivery Service, Howl's Moving Castle, Grave Of The Fireflies, Porco Rosso, Castle In The Sky, Whisper Of The Heart, Perfect Blue, Nausicaa, Ponyo, Akira |
| *Fight Club*, *Se7en*, *The Game* | Memento, Pulp Fiction, The Shawshank Redemption, Reservoir Dogs, The Sixth Sense, Fargo, The Silence Of The Lambs, American Psycho, The Usual Suspects, The Truman Show |

Fight Club does not appear for the romance anchors. The lists are recognisably
about the anchors.

## Conclusions

1. **The dense-centering bug was real and is fixed.** +35% recall, and the
   engine now beats the popularity baseline.
2. **"Popularity bias" was the wrong diagnosis.** Correlation between popularity
   and centrality was 0.078, and the penalty tags it justified are cancelled.
3. **Concentration is not lack of personalisation.** Users with different taste
   get different lists (0.3% overlap). What concentrates is *which few films are
   popular within a taste*, which is closer to correct behaviour than a bug.
4. **The next real lever is breadth.** 6,519 training users and a median of 8
   ratings per film (2 in the raw file) cap how sharp any vector can be.
   data-v2 (263,100 users, median 71 ratings/film) is the fix.

## Held-out user evaluation & taste math (v3)

In-sample numbers above trained on the same users they scored. With `--holdout`,
`prep/evaluate.py` fits sparse SVD on 80% of users (5,216) and scores the
strictly held-out 20% (1,303 users, 500 sampled, k=50):

```bash
python -m reelith.prep.evaluate --raw data/raw/lb10m/train.parquet --holdout --json
```

### Factorization sweep (held-out, dim=64)

On 10M (5,216 train → 1,303 test users) and 145M (20k train → 5k test users):

| Dataset / Variant | `recall@50` | `popularity_recall` | `coverage` | `head_share` |
|---|---|---|---|---|
| 10M: user-center, `s^1.0` (v2) | 0.1751 | 0.1370 | 0.0171 | 0.7955 |
| 10M: user-center, `s^0.5` | 0.1937 | 0.1370 | 0.0270 | 0.6379 |
| **10M: `1 + r/5`, `s^0.5` (shipped)** | **0.2209** | **0.1370** | **0.0292** | **0.7680** |
| 145M full: user-center, `s^0.5` | 0.1005 | 0.1439 | 0.0347 | 0.4000 |
| **145M full (`data-v2`): `1 + r/5`, `s^0.5` (shipped)** | **0.1785** | **0.1439** | **0.0364** | **0.6668** |

Per-user zero-mean centering erased the implicit "chose to watch" signal on
263k users (`0.1005`, losing to popularity `0.1439`). Weighting observed ratings
as `1 + r/5` (1.1..2.0, unobserved strictly `0`) with `u * sqrt(s)` jumped 145M
held-out recall by +77.6% (beating popularity by +24%, at **25.9×** popularity
coverage `0.0014`) and jumped 10M held-out recall to `0.2209` (+61% over
popularity). Double-centering, IDF weighting, and user-L2 normalization all lost
on held-out recall and were rejected.

### `data-v2` live probes (159,093 films, 145.4M ratings, 68s build)

| Anchors / Filter | Top results |
|---|---|
| *Before Sunrise*, *Before Sunset*, *Before Midnight* | About Time (2013), Blue Valentine (2010), Eternal Sunshine of the Spotless Mind (2004), Aftersun (2022), Closer (2004) |
| *Spirited Away*, *My Neighbor Totoro*, *Princess Mononoke* | Ponyo (2008), Whisper of the Heart (1995), When Marnie Was There (2014), Tales from Earthsea (2006), Hunter x Hunter: Phantom Rouge (2013) |
| *Fight Club*, *Se7en*, *Nightcrawler* | Inception (2010), Zodiac (2007), The Prestige (2006), Gone Girl (2014), The Usual Suspects (1995) |
| *Ex Machina*, *Blade Runner 2049* (`genre="Sci-Fi"`, `<= 110m`) | 10 Cloverfield Lane (2016, 104m), Under the Skin (2013, 108m), A Quiet Place (2018, 91m), The Thing (1982, 109m), 2036: Nexus Dawn (2017, 7m) |

### History `S₀` weighting (held-out, on `s^0.5`)

| Scheme | `recall@50` |
|---|---|
| Raw positive rating `0.5..5.0` (old `history_weights`) | 0.1421 |
| User-mean centered (`rating - user_mean`) | 0.1720 |
| Symmetric pivot (`rating - 3.0`) | 0.1846 |
| **Asymmetric signed (`>=3.5`: `r-3`, `<=2`: `0.5*(r-2.5)`, mid `0`)** | **0.1929** |

Raw positive weights pulled `S₀` toward 0.5★–2.0★ dislikes and barely beat the
popularity floor (`0.1421` vs `0.1371`). Asymmetric signed weights lift held-out
`S₀` recall by +35.7% while actively repelling disliked films.

Also tested and skipped: softmax mood-local attention over history vs global `S₀`
on single-anchor held-out recall (`0.0642–0.0707` vs `0.0740` for global `S₀`).

## Gate for future index builds

Any future build must beat `data-v2` on held-out 145M evaluation (`recall ≥ 0.1785`
and `coverage ≥ 0.0364`, beating `popularity_recall`). If it does not, it should
not be published.
