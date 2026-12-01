# Spec: vector-engine — V1

> Module `vector-engine` · Map: [capability-map.md](capability-map.md) · Shared
> conventions: [../SPEC.md](../SPEC.md) §7. This is the module that formalizes
> decision **3c** — it is the primary review item of this spec round.

## Objective

A pure-math Rust kernel (`crates/reelith-engine`, extension module `reelith_engine`) that
memory-maps the embedding artifact, computes cosine scores, applies masking, and —
per decision 3c — retrieves candidates by **Fenwick-tree Lehmer unranking over the
Hilbert-ordered sequence** instead of a greedy max-heap top-k. A `greedy` mode stays
as a test/A-B baseline only.

## Interface (PyO3; plain lists/Vec cross the FFI — no numpy crate)

```python
Engine.open(path: str, n_rows: int, dim: int, hilbert_rank: list[int]) -> Engine
engine.centroid(rows: list[int], weights: list[float] | None) -> list[float]
    # unit-norm mean; weights=None → flat unweighted centroid (spec §4)
engine.query(q: list[float], k: int,
             exclude_rows: list[int] | None,       # watched rows + negative anchors
             restrict_rows: list[int] | None,      # metadata-filtered rows; None = all
             m: int = 50, temperature: float = 0.07,
             weighting: str = "score",             # "score" | "uniform"
             mode: str = "sample",                 # "sample" | "greedy"
             seed: int) -> QueryResult
engine.impute(proxy_rows: list[int]) -> list[float]  # unit-norm mean; MissingAnchor if empty
```

`QueryResult`: `sampled_rows`, `scores`, `greedy_rows` (baseline), `region_size`.
Errors: `reelith_engine.MissingAnchor` (OOV contract), `reelith_engine ValueError`
(bounds/dimension mismatches — validation at the FFI boundary is never cut).

## Query algorithm (formalization of 3c — review item #1)

1. **Score** — `s_i = q · x_i` for all rows in `[all | restrict] ∖ exclude`
   (rows are unit-normalized at export; dot = cosine).
2. **Region** — `R` = top-`m` rows by score (`m ≥ k`, default 50). Relevance gate:
   uniform sampling over all 159k films is noise, so the default region is
   score-restricted. *If the intent was pure exploration sampling over the FULL
   Hilbert sequence (RL action-space polling), say so — see Open Questions.*
3. **Sequence** — order `R` by `hilbert_rank` (artifact sidecar) → the 1D
   space-filling-curve sequence.
4. **Fenwick/Lehmer sampling** (default) — Fenwick tree over the sequence with
   weights `w_i = exp(s_i / temperature)` (or `w_i = 1` when `weighting="uniform"`);
   draw `k` distinct positions by prefix-sum descent (`r ~ U(0, W_total)`, decrement
   the drawn weight). Exact weighted sampling-without-replacement — the
   Fenwick-accelerated generalization of Lehmer permutation unranking; the uniform
   weighting reduces to the classic select-the-j-th-remaining unranking.
   `temperature → 0⁺` converges to greedy top-k.
5. **mode="greedy"** — bounded-heap argmax; baseline for tests and A/B only.

Complexity: scoring O(|U|·d); region select O(|U|); tree build O(m); draws O(k·log m).
Deterministic under `seed`. Performance targets: p95 full query (159k×64, m=50, k=10)
< 20 ms in-kernel; < 100 ms end-to-end through the MCP tool.

## Legacy material adoption (docs/legacy/reference-snippets.md)

The pasted `unranking.rs` / `indexer.rs` / `lib.rs` are the seed of this module, with fixes:

- **Adopt:** `FenwickTree` + `unrank_subset` + `generate_random_lehmer` structure →
  `crates/reelith-engine/src/{fenwick.rs, sampler.rs}`; the `#[pyfunction]` wrapper
  pattern from their *first* `lib.rs`.
- **Fix (bug, must):** `FenwickTree::new` init writes `tree[i] = 1`, overwriting
  child sums already propagated into that node (n=4: yields `[1,1,1,1]` instead of
  `[1,2,1,4]`; `find_kth(2)` then returns 5 — out of bounds). Correct is `tree[i] += 1`.
- **Fix:** `generate_random_lehmer` uses `thread_rng()` → replace with
  `StdRng::seed_from_u64(seed)`; determinism is a gated success criterion.
- **Fix:** add the f64 **weighted** Fenwick variant — it is the default mode; the
  legacy uniform code survives as `weighting="uniform"`. (Their second `lib.rs`
  registers plain fns via `wrap_pyfunction!` — it cannot compile; those fns are
  not `#[pyfunction]`.)
- **Adopt:** `indexer.rs` mmap + header/size validation pattern → `Engine::open`,
  with the LREC header (magic+version). The single `unsafe { Mmap::map(&file) }`
  keeps a one-line SAFETY comment (local static file) — the kernel's only `unsafe`.
- **Reject:** `faiss-sys` (an ANN index for a 40 MB brute-force problem; a system
  C++ dependency that breaks the offline/local goal; nobody asked for ANN);
  `numpy`/`ndarray` crates (largest FFI payload is ~1.2 MB of i64 ranks, once —
  plain lists suffice).

## Testing

`cargo test`: Fenwick vs brute force; unranking determinism/seed-pinning; properties
(sample ⊆ region, distinct, mask-compliant; uniform ≈ Monte-Carlo uniform; greedy ==
brute force on toy). `tests/engine/` (pytest over FFI): toy-fixture exact neighbors,
`MissingAnchor`, bounds validation.

## Success criteria (maps to ../SPEC.md §7.8 #3)

- Sampled results: distinct, unwatched, filter-compliant, seed-deterministic;
  p95 targets above. Greedy == numpy brute-force top-k on the toy fixture.

## Boundaries (delta)

- No I/O beyond mmapping `embeddings.bin`; no network; no metadata parsing; no
  SQLite — the exclusion set crosses the FFI from `local-state` via the server
  (deviation from spec §4's literal wording, per approved assumptions: the kernel
  stays pure).

## Resolved review items (approved 2026-11-30)

1. Candidate-region semantics: score-weighted top-m region → Hilbert order →
   weighted Fenwick/Lehmer draws — approved; uniform full-sequence sampling
   confirmed rejected as noise.
2. Defaults `m=50`, `temperature=0.07`, `alpha=0.7`, `eta=0.1` — approved.
3. Hilbert quantization at 1 bit/dim (u64 key, order-1 curve) — approved as a
   deliberate V1 optimization.
