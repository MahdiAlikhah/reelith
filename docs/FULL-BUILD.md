# Building artifacts

Artifacts are built once, offline, and then served read-only. The runtime never
needs the `prep` dependency group.

## Test fixture

Deterministic, 200 synthetic films, committed to git. Regenerating it must
produce byte-identical files:

```bash
uv run python -m reelith.prep fixture --outdir fixtures/toy
git diff --exit-code fixtures/toy     # no diff = deterministic
```

## Dev-scale artifact (10M ratings)

```bash
uv sync --group prep
uv run python -m reelith.prep build \
    --dataset titouann/letterboxd-10m-movies-ratings-2025 \
    --outdir data/artifacts/dev \
    --seed 42
```

## Full artifact (145M ratings, ~159k films)

```bash
uv sync --group prep
uv run python -m reelith.prep build \
    --dataset titouann/letterboxd-140M-movies-ratings-2026 \
    --outdir data/artifacts/full \
    --seed 42
```

Expect a multi-GB download into `data/raw/` and a long single-threaded ALS run.
Nothing in `data/` is committed.

## Stages

1. **fetch** — both parquets into `data/raw/<org>__<dataset>/`, cached; a second
   run downloads nothing.
2. **load** — validates required columns and names the actual ones if upstream
   renamed something.
3. **ALS** — confidence-weighted factorization, `c = 1 + 40·rating/5`,
   `factors=128`, `regularization=0.05`, `iterations=20`.
4. **reduce** — UMAP to 64-d (cosine) when `umap-learn` is installed; seeded
   random projection otherwise.
5. **hilbert** — 1 bit/dim at the per-dimension median, reflected Gray code,
   unique ranks `0..N-1`.
6. **export** — unit-normalized rows, sidecar parquet, `meta.json`.

## Structural invariants

These hold for any artifact and are asserted by the test suite:

- every row is unit length;
- `hilbert_rank` values are exactly `0..N-1`, each used once;
- `len(films) == header.n_rows` and the byte length is exactly
  `16 + N·dim·4`;
- `meta.json` records `dataset`, `seed`, `dim`, and which reduction ran.

Byte-exactness is *not* promised across machines for real datasets — only for
the committed toy fixture. UMAP in particular is sensitive to its own version.

## Offline environments

See [OFFLINE-BUILD.md](OFFLINE-BUILD.md). Without network, `implicit` and
`umap-learn` cannot be installed; the pipeline then uses the numpy ALS and the
random projection described above. `meta.reduction` records which ran.
