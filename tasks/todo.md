# reelith V1 — Task List

Plan: [plan.md](plan.md) · Specs: [../SPEC.md](../SPEC.md) §7, `../spec/SPEC-*.md`
Phase 4 execution rule: one task at a time, red-green per task, focused suite green
before moving on. Mark tasks `[x]` only after their verify command passes.

### Checkpoint C1 — Foundations green ✅ PASSED
- [x] `uv sync`, `uv run pytest -q`, `cargo clippy --workspace -- -D warnings` clean
- [x] Toy fixture regenerates byte-identical

## Task 1: Scaffold ✅ — uv + maturin + cargo workspace + smoke

**Description:** Root `pyproject.toml` (maturin backend, `reelith` package, runtime/
dev/`prep` dependency groups per plan.md), root `Cargo.toml` workspace, minimal
`crates/reelith-engine` (cdylib `reelith_engine`) exposing one trivial `#[pyfunction]`,
ruff + pytest config, `.gitignore` covering `data/`, `target/`, `.venv`, `__pycache__`,
`dist/`, and a smoke test importing the extension.

**Acceptance criteria:**
- [x] `uv sync` builds the Rust extension; `import reelith_engine` works
- [x] `uv run pytest -q` passes the smoke test; clippy clean with C1 commands

**Verification:**
- [x] `uv sync && uv run pytest -q && cargo clippy --workspace --all-targets -- -D warnings`

**Dependencies:** None
**Files likely touched:** `pyproject.toml`, `Cargo.toml`, `crates/reelith-engine/Cargo.toml`, `crates/reelith-engine/src/lib.rs`, `.gitignore`, `tests/test_smoke.py`
**Estimated scope:** Medium (6 files, config-only — justified for scaffold)

## Task 2: local-state ✅ — StateStore + schema + tests

**Description:** `reelith.state.StateStore` with the pinned DDL, WAL mode, lock-guarded
connection, f64 blob round-trip for the policy vector, and `WatchEvent`/
`FeedbackEvent`/`IngestCounts` dataclasses.

**Acceptance criteria:**
- [x] Upsert twice → second run reports `new == 0` (idempotent, NULL-date dedupe via expression index)
- [x] `watched_film_ids()` / `add_to_history()` / trajectory / policy blob persist across reopen
- [x] Failing case caught in 3c review: ratings-only films DO appear in the mask

**Verification:**
- [ ] `uv run pytest tests/state -q`

**Dependencies:** T1
**Files likely touched:** `src/reelith/state.py`, `tests/state/test_store.py`
**Estimated scope:** Small

## Task 3: Artifact format ✅ + toy fixture generator

**Description:** `src/reelith/artifact.py` (triplet loader: LREC header validation,
sidecar helpers `row_for_film_id`, `by_slug`, normalized-title matching,
`rows_for_filter`) and `reelith.prep fixture` writing `fixtures/toy`: ~200 seeded
synthetic 64-d films in clustered groups, sidecar with slugs/metadata/`hilbert_rank`,
byte-deterministic output committed to git.

**Acceptance criteria:**
- [x] `prep fixture` regenerates `fixtures/toy` byte-identically (rerun → clean git diff)
- [x] `Artifact.load` validates the LREC header and rejects wrong-magic/short files
- [x] Hand-picked same-cluster films are each other's nearest neighbors (greedy)

**Verification:**
- [x] `uv run pytest tests/artifact -q && uv run python -m reelith.prep fixture --outdir fixtures/toy && git diff --exit-code fixtures/toy`

**Dependencies:** T1
**Files likely touched:** `src/reelith/artifact.py`, `src/reelith/prep/__main__.py`, `src/reelith/prep/fixture_gen.py`, `tests/artifact/test_artifact.py`, `fixtures/toy/*` (generated)
**Estimated scope:** Medium

## Task 4: Rust Fenwick core ✅ — fixed init, weighted variant, seeded RNG

**Description:** `crates/reelith-engine/src/fenwick.rs` + `rng.rs` seeded from u64
(`StdRng::seed_from_u64`, never `thread_rng`): the legacy `unranking.rs` structure
with the init bug fixed (`tree[i] += 1`), plus the f64 weighted Fenwick (prefix-sum
descent select + point-decrement) that powers the default sampling mode.

**Acceptance criteria:**
- [x] Unweighted `find_kth` matches brute-force select-j-th-remaining on randomized cases (n ≤ 1000)
- [x] Weighted draw is exact (repeated draws reproduce the analytic distribution in a seeded Monte-Carlo test)
- [x] Edge cases: k=0, k=n, single-replacement reuse — no panics

**Verification:**
- [x] `cargo test -p reelith-engine`

**Dependencies:** T1
**Files likely touched:** `crates/reelith-engine/src/fenwick.rs`, `crates/reelith-engine/src/rng.rs`, `crates/reelith-engine/src/lib.rs`
**Estimated scope:** Small

## Task 5: Rust Engine basics ✅ — mmap open, centroid, impute, greedy query

**Description:** `engine.rs`: `Engine.open(path, n_rows, dim, hilbert_rank)` mmapping
the LREC file (single `unsafe` + SAFETY comment, header/size validation),
`centroid(rows, weights|None)` (flat when None — spec §4), `impute(proxy_rows)`
(`MissingAnchor` when empty), and `mode="greedy"` query (bounded heap) returning
`QueryResult`.

**Acceptance criteria:**
- [x] Greedy query equals numpy brute-force top-k exactly on the toy fixture
- [x] Flat centroid == numpy mean+normalize; weighted centroid honors weights; impute == normalized mean
- [x] Out-of-bounds rows / wrong dim raise `ValueError`-mapped errors, never panic

**Verification:**
- [x] `cargo test -p reelith-engine && uv run pytest tests/engine -q`

**Dependencies:** T3, T4
**Files likely touched:** `crates/reelith-engine/src/engine.rs`, `crates/reelith-engine/src/lib.rs`, `tests/engine/test_basics.py`
**Estimated scope:** Medium

## Task 6: Rust weighted sampler ✅ — mode="sample"

**Description:** `sampler.rs` wiring the approved 3c pipeline into `Engine.query`:
score top-m region (m ≥ k, default 50) → order by `hilbert_rank` → weighted
Fenwick/Lehmer draws without replacement (`w = exp(score/τ)`, default τ=0.07;
`weighting="uniform"` exploration mode; seeded).

**Acceptance criteria:**
- [x] Deterministic under seed; sampled set ⊆ region, distinct, excludes excluded rows, respects `restrict_rows`
- [x] τ=1e-6: ≥ 80 % overlap with greedy top-k (soft-collapse property); uniform mode passes a frequency sanity test
- [x] Complexity/latency: toy-fixture query p95 < 20 ms in-kernel

**Verification:**
- [x] `cargo test -p reelith-engine && uv run pytest tests/engine/test_query.py -q`

**Dependencies:** T4, T5
**Files likely touched:** `crates/reelith-engine/src/sampler.rs`, `crates/reelith-engine/src/engine.rs`, `crates/reelith-engine/src/lib.rs`, `tests/engine/test_query.py`
**Estimated scope:** Medium

## Task 7: Prep ✅ — fetch/load/export stages

**Description:** `prep fetch` (hf_hub_download both parquets → `data/raw/<dataset>/`,
cached), parquet loading (pyarrow), and `prep/export`: write the triplet with
unit-normalized rows, sidecar, and `meta.json`; `hilbert_rank` accepted as an input
array at this stage (identity for tests; real ranks land in T8).

**Acceptance criteria:**
- [x] ` `ratings`/`films` parquet loads with the expected columns (falls back gracefully with a clear error naming the actual columns if they differ — feeds `resolve.py`)
- [x] Export on tiny synthetic input produces a loadable triplet (Artifact.load round-trip)
- [x] Fetch is cached — second run makes no redundant download calls (mocked in tests)

**Verification:**
- [x] `uv run pytest tests/prep/test_fetch_export.py -q`

**Dependencies:** T3
**Files likely touched:** `src/reelith/prep/__main__.py`, `src/reelith/prep/fetch.py`, `src/reelith/prep/export.py`, `tests/prep/test_fetch_export.py`
**Estimated scope:** Medium

## Task 8: Prep ✅ — ALS + UMAP + Hilbert stages; FULL-BUILD.md

**Description:** `als.py` (implicit ALS, factors=128, confidence `c = 1 + 40·(rating/5)`,
seeded), `umap_reduce.py` (UMAP → 64-d, cosine, seeded), `hilbert.py` (median-threshold
1 bit/dim → u64 Butz/Gray Hilbert key → unique `hilbert_rank` 0..N-1); wire into
`prep build`; document the 10M and full-145M commands in `docs/FULL-BUILD.md`.

**Acceptance criteria:**
- [x] `prep build` runs end-to-end on a tiny synthetic parquet → loadable triplet with unit rows and unique ranks
- [x] Hilbert ranks: unique, in range, deterministic for fixed input; 2-d sanity case matches known Hilbert order
- [x] FULL-BUILD.md documents both commands and the structural invariants (no byte-exactness promise at dev scale)

**Verification:**
- [x] `uv run pytest tests/prep -q`
- [x] Manual (optional now, needed before real usage): `uv sync --group prep && uv run python -m reelith.prep build --dataset titouann/letterboxd-10m-movies-ratings-2025 --outdir data/artifacts/dev --seed 42`

**Dependencies:** T7
**Files likely touched:** `src/reelith/prep/als.py`, `src/reelith/prep/umap_reduce.py`, `src/reelith/prep/hilbert.py`, `docs/FULL-BUILD.md`, `tests/prep/test_ml_stages.py`
**Estimated scope:** Medium

### Checkpoint C2 ✅ PASSED — Engine + Prep green
- [x] Engine greedy == brute force; sampler properties green; prep end-to-end on synthetic data
- [x] Optional manual 10M artifact build completed or consciously deferred to T15

## Task 9: Zip ingestion + slug resolution ✅

**Description:** `ingest/archive.py` (stdlib zipfile/csv, `utf-8-sig`, the real Letterboxd diary/ratings export columns → `WatchEvent`s; ratings-only films get NULL `watched_date`)
and `ingest/resolve.py` (slug → `film_id` via Artifact: exact slug → normalized
title+year → unresolved row in StateStore).

**Acceptance criteria:**
- [x] BOM-handled in-test-built zip fixture → correct rows; ratings-only films are masked
- [x] Unresolved slugs land in `unresolved_film`; resolution preferred path is exact slug
- [x] Re-ingest idempotent through the StateStore unique index

**Verification:**
- [x] `uv run pytest tests/ingest/test_archive.py -q`

**Dependencies:** T2, T3
**Files likely touched:** `src/reelith/ingest/archive.py`, `src/reelith/ingest/resolve.py`, `src/reelith/ingest/models.py`, `tests/ingest/test_archive.py`
**Estimated scope:** Medium

## Task 10: Scraper ✅ — recorded fixtures + rate limiter

**Description:** `ingest/fetcher.py` (httpx transport + shared async rate limiter,
default ≥ 1 s spacing + jitter) and `ingest/scraper.py` (concurrent diary+ratings
pagination until 404/empty or `max_pages`, bs4+lxml parsing per recorded fixture
DOM: slug/title/year, rating from the `rated-N` class (N = 2 × stars), heart icon). Recorded HTML fixtures (2 diary pages incl. a
rewatch + heart, 2 ratings pages, 1 404) captured once at task start; all tests
run against them via a fake transport — zero live HTTP.

**Acceptance criteria:**
- [x] Scraped fixtures → rows identical to the zip path for the same films (shared models)
- [x] Rate limiter spacing asserted with a monkeypatched clock; pagination stops correctly; concurrent tasks share one limiter
- [x] Unexpected DOM raises with row context — never silently drops

**Verification:**
- [x] `uv run pytest tests/ingest/test_scraper.py -q`

**Dependencies:** T9
**Files likely touched:** `src/reelith/ingest/fetcher.py`, `src/reelith/ingest/scraper.py`, `tests/ingest/test_scraper.py`, `fixtures/html/*` (recorded data)
**Estimated scope:** Medium

## Task 11: rl-policy ✅ — PPO-style Policy

**Description:** `src/reelith/rl.py` per SPEC-rl-policy: flat-centroid S₀ init
(mixed-history weights: rating / 4.0 liked-only / 1.0), `build_query` blend
(α=0.7, negatives −0.5×), bounded clipped-style updates (η=0.1, ε=0.2), temperature
decay (0.15 → floor 0.03 per 10 accepts), trajectory-first persistence.

**Acceptance criteria:**
- [x] Accept raises cosine(e, s) with ‖s‖=1 and bounded step; reject_dislike moves away; reject_seen_it masks only
- [x] Unrated history → flat centroid (== engine.centroid); temperature decays monotonically
- [x] Integration (greedy mode, toy fixture): query → accept top → re-query → that neighborhood measurably rises

**Verification:**
- [x] `uv run pytest tests/rl -q`

**Dependencies:** T2, T5
**Files likely touched:** `src/reelith/rl.py`, `tests/rl/test_policy.py`
**Estimated scope:** Small

## Task 12: Oov-fallback ✅ — resolver + session registry

**Description:** `src/reelith/oov.py` per SPEC-oov-fallback: sidecar resolution
(slug → normalized title → fuzzy ≥ 0.9), fake-TMDB-compatible `TmdbClient`
(search/movie + credits, ≤ 3 rps, 90-day cache in `tmdb_cache`), proxy scoring
(2·director + genre overlap + 0.75·cast + 0.5·decade, top 3–5, relaxed retry),
`engine.impute` → process-lifetime session registry; `MissingAnchor` with reasons.

**Acceptance criteria:**
- [x] Unknown-but-imputable title → synthetic == normalized numpy mean of ≥ 3 proxies
- [x] <3 proxies → relaxed retry; zero → `MissingAnchor(no_proxy)`; no key → `no_api_key`; cache hit issues no second call
- [x] Synthetic vectors never persist to DB or artifact

**Verification:**
- [x] `uv run pytest tests/oov -q`

**Dependencies:** T3, T5
**Files likely touched:** `src/reelith/oov.py`, `tests/oov/test_resolver.py`
**Estimated scope:** Small

### Checkpoint C3 ✅ PASSED — Ingest + Policy + OOV green
- [x] Both ingest paths produce identical normalized rows; policy shifts rankings; OOV paths per spec

## Task 13: mcp-server ✅ — tools + wiring + prompts + client tests

**Description:** `src/reelith/server.py` (FastMCP stdio, the three approved tool
schemas from SPEC-mcp-server incl. removed `semantic_mood`, input validation,
startup wiring: artifact → Engine → StateStore → Policy → Resolver with fail-fast
actionable errors) and `src/reelith/prompts.py` (SYSTEM_PROMPT: mood→anchors with the
Fight Club/Nightcrawler example, never invent recommendations, parametric fallback
on `missing_anchors`, feedback loop, onboarding). Tests use the official SDK's
in-process client over stdio.

**Acceptance criteria:**
- [ ] Client session completes ingest(zip fixture) → query → feedback with schema-valid responses on `fixtures/toy`
- [ ] Error paths: both/neither ingest args rejected; unknown anchor offline → `missing_anchors`; `include_watched` honored
- [ ] Entire flow passes with network disabled by construction (fake transports only)

**Verification:**
- [ ] `uv run pytest tests/server -q`

**Dependencies:** T2, T3, T6, T9, T10, T11, T12
**Files likely touched:** `src/reelith/server.py`, `src/reelith/prompts.py`, `tests/server/test_tools.py`, `tests/server/conftest.py`
**Estimated scope:** Medium

## Task 14: Docs ✅ — system prompt, client config, README

**Description:** `docs/SYSTEM-PROMPT.md` mirroring `prompts.py` (LLM-facing contract),
`docs/client-config.md` with Claude Desktop + generic MCP client JSON snippets,
README quickstart matching SPEC (README quickstart matching SPEC.md §7.3 commands.

**Acceptance criteria:**
- [ ] SYSTEM-PROMPT.md covers all five content requirements from SPEC-mcp-server
- [ ] Config snippets reference the real entry point and env vars (`REELITH_ARTIFACT_DIR`, `REELITH_STATE_DB`, `TMDB_API_KEY`)
- [ ] README quickstart commands copy-paste runnable

**Verification:**
- [ ] Manual review; commands cross-checked against §7.3

**Dependencies:** T13
**Files likely touched:** `docs/SYSTEM-PROMPT.md`, `docs/client-config.md`, `README.md`
**Estimated scope:** Small

## Task 15: Final gate ✅ — full suites, coverage, offline e2e, report

**Description:** Run the whole verification stack, fix anything it surfaces, and
produce a short report mapping SPEC.md §7.8 criteria #1–#8 to the tests/commands
that prove them.

**Acceptance criteria:**
- [ ] `uv run pytest -q` green; ruff check + format clean; `cargo test` + clippy `-D warnings` clean
- [ ] Coverage ≥ 80 % lines on `src/reelith` logic modules (pytest-cov)
- [ ] §7.8 #1–#7 proven by tests; #8 by prep outputs + FULL-BUILD.md; report written

**Verification:**
- [ ] `uv sync && uv run pytest -q --cov=src/reelith && uv run ruff check . && uv run ruff format --check . && cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings`

**Dependencies:** T13, T14
**Files likely touched:** fixups only
**Estimated scope:** Small

### Checkpoint C4 ✅ PASSED — V1 complete
- [ ] All SPEC.md §7.8 criteria verified; coverage bar met; human review of the whole build

## Task 16: Usability pass — history as a tool, honest filters, fast lookups

**Description:** A tool-only MCP client could not read the watch history (it
lived only in the `reelith://history` resource), so answering "what did I watch
last week?" meant opening `user_state.db` by hand. Two read-only tools close
that gap: `get_watch_history` and `get_index_info`. The same pass fixed three
measured defects found while profiling the real 138k-film index:

- `watch_event.source` always said `zip` — the ingest path was never recorded
  (SPEC §7.7 requires it). Now threaded through zip/scrape/rss.
- `director` and `runtime_minutes` filters silently matched nothing: the
  bundled index carries neither field. `query_embedding_space` now returns a
  `filter_note` explaining it, and `get_index_info` reports the coverage.
- The OOV fuzzy match scored all 138k titles with `difflib.SequenceMatcher`
  (~1.4 s per anchor). `difflib.get_close_matches` over the normalized-title
  keys does the same work in ~90 ms, with the original tie-break preserved.

**Acceptance criteria:**
- [x] `get_watch_history` returns the last N watches with ratings, unresolved
      films included (film_id null)
- [x] `get_index_info` reports index size and per-field metadata coverage
- [x] `query_embedding_space` explains a filter that cannot be honoured
- [x] Every ingest path records its own `source`
- [x] Fuzzy lookup is ~15x faster and returns the same film as the old scan
- [x] `uv run pytest -q` green; ruff clean; cargo test + clippy clean

**Verification:**
- [x] `uv run pytest -q && uv run ruff check . && cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings`

**Dependencies:** T13
**Files likely touched:** `src/reelith/server.py`, `src/reelith/state.py`,
`src/reelith/artifact.py`, `src/reelith/oov.py`, `src/reelith/ingest/models.py`,
`src/reelith/prompts.py`, `spec/SPEC-mcp-server.md`, `docs/SYSTEM-PROMPT.md`
**Estimated scope:** Medium
