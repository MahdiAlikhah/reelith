# Spec: embedding-prep — V1

> Module `embedding-prep` · Map: [capability-map.md](capability-map.md) · Shared
> conventions: [../SPEC.md](../SPEC.md) §7.

## Objective

One-shot CLI that turns the Hugging Face parquet (ratings + films) into the artifact
triplet consumed by `vector-engine`, `mcp-server`, `letterboxd-ingest`, and
`oov-fallback`, plus the committed toy fixture used by every test. Not a runtime
component; runs offline after a single dataset download.

## Interface (the artifact triplet is the contract)

```
data/artifacts/<name>/
  embeddings.bin    magic "LREC" (4B) | u32 version=1 | u32 N | u32 dim
                    | N×dim float32 LE row-major, rows unit-normalized; row order = row_index
  films.sidecar.parquet  film_id, row_index, slug, title, year, runtime_minutes,
                         director, genres[], themes[], tmdb_id, imdb_id, hilbert_rank
  meta.json         dataset id + revision sha, ALS/UMAP params, seed, bits_per_dim,
                    created_at, tool versions
```

Loaded everywhere via `reelith.artifact.Artifact.load(dir)` — helpers:
`row_for_film_id`, `by_slug`, `by_film_id`, `normalize_title` matching,
`fuzzy_title` (≥ 0.9, via `difflib.get_close_matches` over the normalized-title
keys — ~90 ms on the 138k-film index, against ~1.4 s for scoring every title),
`rows_for_filter(director, year_min, year_max, runtime_max)` (metadata filters are served here, in Python, from
the sidecar — never in Rust). The legacy prototype's bare 8-byte header
(`[N, dim]`) is rejected: no existing artifact files exist to stay compatible with,
and a magic+version prevents silently mmapping the wrong file.

## Pipeline (CLI: `python -m reelith.prep build|fixture`)

1. **fetch** — `huggingface_hub.hf_hub_download` both parquets → `data/raw/<dataset>/` (cached).
2. **factorize** — `implicit.als.AlternatingLeastSquares(factors=128, regularization=0.05,
   iterations=20, random_state=seed)` on confidence `c = 1 + 40·(rating/5)`.
3. **reduce** — `umap.UMAP(n_components=64, n_neighbors=25, min_dist=0.1, metric='cosine',
   random_state=seed)` → film factors (N×64).
4. **hilbert** — per-dim median threshold → 1 bit/dim → N-d Hilbert distance (Butz/Gray,
   vectorized numpy, fits a u64 key at 64 dims) → `hilbert_rank` (unique 0..N-1).
   `shortcut: 1 bit/dim is a coarse order-1 curve; bump bits_per_dim if the Hilbert
   sequence's locality proves too weak for sampling, at key-width cost.`
5. **export** — normalize rows to unit norm, write the triplet.

Dev scale = `titouann/letterboxd-10m-movies-ratings-2025`; full-145M command documented
in `docs/FULL-BUILD.md`, not gated (decision 2a).

## Fixture

`python -m reelith.prep fixture --outdir fixtures/toy` — synthetic
clustered 64-d vectors (~200 fake films, seeded), sidecar with fake slugs/metadata,
same binary format; byte-deterministic, committed. Tests pin hand-computed neighbors
against it. Real-sample fixtures stay local (CC-BY-NC-4.0 derived data is not committed).

## Testing

`tests/prep/`: stage unit tests on a tiny synthetic parquet (10 users / 20 films);
toy fixture byte-determinism (rerun → identical bytes); structural invariants at dev
scale: shapes, unit norms, unique `hilbert_rank`, ≥ 95 % slug resolution smoke.
Byte-exactness is **not** gated on dev-scale runs (thread scheduling in ALS/UMAP).

## Success criteria (maps to ../SPEC.md §7.8 #8)

- Dev-scale build completes unattended and produces a loadable triplet.
- Toy fixture is byte-deterministic with pinned hand-computed neighbors.

## Boundaries (delta)

- Writes only under `data/` and `fixtures/`; never commits raw or derived real data.

## Out of scope (deferred)

- Streaming/ann-benchmark pipelines; GPU factorization; artifact format v2.

## Open questions

- Films-table column names and slug availability get verified by reading the parquet
  schema at implementation start; fallback is normalized title+year matching
  (handled in `letterboxd-ingest/resolve.py`).
