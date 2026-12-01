# Implementation Plan: reelith — Local MCP Letterboxd Recommendation Agent (V1)

Source specs: [../SPEC.md](../SPEC.md) (§7 addendum = approved decisions),
[../spec/capability-map.md](../spec/capability-map.md) (approved map), and the seven
module specs in `spec/`. All open review items were resolved 2026-11-30.

## Overview

Build the seven approved modules bottom-up in four phases: foundations (scaffold,
SQLite state, artifact format + toy fixture), then the Rust engine and the prep
pipeline (parallelizable), then ingestion, RL policy, and OOV, and finally the MCP
server, docs, and the full verification gate. Every task ends with its focused test
suite green — no task is "done" without its verify command passing.

## Architecture decisions

- **One uv/maturin package.** Root `pyproject.toml` (build-backend maturin) +
  root `Cargo.toml` workspace holding `crates/reelith-engine` (cdylib →
  `reelithengine` extension). No second package manager.
- **Dependency split.** Runtime deps stay light (`mcp`, `numpy`, `pyarrow`, `httpx`,
  `beautifulsoup4`, `lxml`). Heavy one-shot pipeline deps (`huggingface_hub`,
  `implicit`, `umap-learn`, `scipy`, `pandas`) go in an optional `prep` group —
  the server never needs numba on its import path (`uv sync --group prep` only for
  builds). Dev group: `pytest`, `pytest-cov`, `ruff`.
- **The artifact triplet is the only Rust↔Python data contract** (LREC header,
  unit-norm rows, sidecar with `hilbert_rank`) — produced by prep, consumed by
  everyone; the kernel gets plain lists across the FFI.
- **Kernel purity.** Exclusion/restriction sets cross the FFI from Python; the
  engine does no SQLite, network, or metadata work. Its only `unsafe` is the
  single `Mmap::map` with a SAFETY comment.
- **Sampler semantics (approved 3c).** score-weighted top-m region (m=50) →
  ordered by `hilbert_rank` → weighted Fenwick/Lehmer draws without replacement
  (`w = exp(score/τ)`, τ=0.07; uniform = exploration mode; greedy = test baseline).
- **Toy fixture first.** `fixtures/toy` (synthetic, byte-deterministic, committed)
  backs every test; real data stays under gitignored `data/`.

## Task List

Details (acceptance criteria, verification, files, scope) live in
[todo.md](todo.md). Order: phases are sequential; tasks within a phase follow the
dependency graph below.

### Phase 1: Foundations
- [x] T1 Scaffold: uv + maturin + cargo workspace + smoke
- [x] T2 local-state: StateStore + schema + tests
- [x] T3 Artifact format + toy fixture generator

### Checkpoint C1 (after T3)
- [x] `uv sync`, `uv run pytest -q`, `cargo clippy --workspace -- -D warnings` all clean
- [x] Toy fixture regenerates byte-identical

### Phase 2: Engine + Prep (two parallelizable tracks)
- [x] T4 Rust Fenwick core (fixed init, weighted variant, seeded RNG)
- [x] T5 Rust Engine basics: mmap open, centroid, impute, greedy query
- [x] T6 Rust weighted sampler: mode="sample" + properties + FFI tests
- [x] T7 Prep: fetch/load/export stages
- [x] T8 Prep: ALS + UMAP + Hilbert stages; FULL-BUILD.md

### Checkpoint C2 (after T8)
- [x] Engine greedy == numpy brute-force top-k on toy fixture
- [x] Sampler properties green; `prep build` runs end-to-end on tiny synthetic data
- [x] Manual dev-scale (10M) run documented — optional to execute now

### Phase 3: Ingest, Policy, OOV
- [x] T9 Zip ingestion + slug resolution
- [x] T10 Scraper + recorded HTML fixtures + rate limiter
- [x] T11 rl-policy: PPO-style Policy + updates
- [x] T12 OOV resolver + fake TMDB + session registry

### Checkpoint C3 (after T12)
- [x] Both ingest paths produce identical normalized rows
- [x] Accept-feedback shifts rankings; temperature decays
- [x] OOV imputes / bypasses per spec

### Phase 4: Server, Docs, Gate
- [x] T13 MCP server: tools + wiring + prompts + in-process client tests
- [x] T14 Docs: SYSTEM-PROMPT.md, client config, README quickstart
- [x] T15 Final gate: full suites, coverage ≥ 80 %, offline e2e, verification report

### Checkpoint C4 — Complete
- [x] All SPEC.md §7.8 criteria verified; human review

## Dependency graph
```
T1 ──┬── T2 ──┬── T9 ── T10 ──┐
     │       │                ├── T13 ── T14 ── T15
     └── T3 ──┼── T4 ── T5 ── T6 ── T11
             │       └── T12
             └── T7 ── T8
```
- After C1: track A (T4→T5→T6), track B (T7→T8), track C (T9→T10) are independent.
- T11 needs T2+T5; T12 needs T3+T5. T13 needs T2, T3, T6, T9–T12.

## Verification commands (from SPEC.md §7.3)

```
uv sync && uv run maturin develop
uv run pytest -q                      # or: uv run pytest tests/<area> -q
uv run ruff check . && uv run ruff format --check .
cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings
```

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Letterboxd DOM drift breaks the scraper | Med | Parser pinned to recorded fixtures; parse failures are loud with row context, never silent; zip path unaffected |
| HF films-table columns differ from assumed names | Med | Verify parquet schema at T7 start; normalized title+year fallback in `resolve.py` |
| umap-learn/numba wheel pain on Windows | Med | Prep deps isolated in the optional `prep` group; runtime never imports them |
| ALS/UMAP nondeterminism at dev scale | Low | Byte-exactness gated only on the synthetic toy fixture; dev-scale asserts structural invariants |
| pyo3/mcp SDK version churn | Low | Exact pins chosen at T1, adjusted once if needed |
| Scraping rate-limited/blocked in user's environment | Med | Zip fallback is the deterministic path; tool reports partial progress and next-page hint |

## Open Questions

None — all review items resolved and recorded in SPEC.md §7.1 and
spec/SPEC-vector-engine.md (2026-11-30).
