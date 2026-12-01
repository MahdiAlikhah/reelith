# Capability Map: reelith — Local MCP Letterboxd Recommendation Agent

Status: **approved** (2026-11-30). Module specs live alongside this map as
`spec/SPEC-<module>.md`. Owner decisions 2a / 3c / 4a / 5a / 6b are recorded in
[`../SPEC.md`](../SPEC.md) §7.1; the 3c algorithm (Hilbert order + Fenwick-tree
Lehmer unranking) is formalized in [`SPEC-vector-engine.md`](SPEC-vector-engine.md).

System spec: [`../SPEC.md`](../SPEC.md) (user-provided, saved verbatim).

## Modules

| Module id | Responsibility | Depends on |
|---|---|---|
| `local-state` | SQLite `user_state.db`: schema + typed access layer for watch history, explicit ratings, and RL trajectory logs | — |
| `embedding-prep` | One-shot build pipeline: Hugging Face parquet (ratings + films) → collaborative-filtering factors → UMAP reduction → binary embedding artifact (film ids + float32 matrix, mmap-able) + metadata sidecar (slug, title, year, runtime, director); also emits the small fixture used by all tests | — |
| `vector-engine` | Math kernel (Rust/PyO3): memory-mapped embedding space, cosine similarity, hard-negative masking against watch history, top-k retrieval, synthetic-vector primitive for OOV injection, structured missing-anchor error | `local-state` (read-only schema dep); artifact format of `embedding-prep` |
| `letterboxd-ingest` | Dual ingestion into `local-state`: concurrent, paginated, rate-limited scraping of `/{username}/films/diary/` + `/{username}/films/ratings/`, and local `.zip` parsing (`diary.csv`, `ratings.csv`); slug → film-id resolution | `local-state` |
| `rl-policy` | PPO-style single-user policy: flat centroid S₀ for unrated histories, exploration bias while variance is high, feedback-driven coordinate updates from trajectory logs | `local-state`, `vector-engine` |
| `oov-fallback` | OOV pipeline: TMDB metadata lookup → select 3–5 proxy films → engine-side vector imputation; parametric-bypass missing-anchor error contract | `vector-engine` |
| `mcp-server` | Python `stdio` MCP server (official SDK): tools `ingest_letterboxd_data`, `query_embedding_space`, `record_rl_feedback`; wires the other modules; system-prompt doc for the BYO LLM | `local-state`, `letterboxd-ingest`, `vector-engine`, `rl-policy`, `oov-fallback` |

**Build order:** `local-state` → (`embedding-prep` ∥ `vector-engine` ∥ `letterboxd-ingest`) → (`rl-policy` ∥ `oov-fallback`) → `mcp-server`

## Notes

- **Traceability** — the system spec's five conceptual modules map onto build modules:
  spec's *MCP Client* and *Semantic Router* are external (BYO) and out of build scope;
  *MCP Server* → `mcp-server` + `letterboxd-ingest` + `oov-fallback` + `rl-policy`
  (behaviors exposed through its tools); *Vector Engine* → `embedding-prep` +
  `vector-engine`; *Local State* → `local-state`.
- **Verified data facts** (2026-11-30):
  [`titouann/letterboxd-140M-movies-ratings-2026`](https://huggingface.co/datasets/titouann/letterboxd-140M-movies-ratings-2026)
  exists — 145,446,611 half-star ratings by 263,100 users over **159,093 films**,
  parquet, ~1.3 GB, CC-BY-NC-4.0, films table with genres/themes, directors, cast,
  runtime, release date, IMDb/TMDB ids. It ships **ratings + films tables only, no
  precomputed embeddings** — the spec's "pre-computed UMAP embedding space" must be
  produced by this project (`embedding-prep`). A 159k × 64-d float32 index is ≈ 41 MB:
  comfortably local. Dev-scale sibling:
  [`titouann/letterboxd-10m-movies-ratings-2025`](https://huggingface.co/datasets/titouann/letterboxd-10m-movies-ratings-2025).
- `vector-engine`'s dependency on `embedding-prep` is a data-format contract, not a code dependency.
- Metadata filters (director / year / runtime) are served from the films sidecar; TMDB
  is used only for OOV imputation.
- A thin `mcp-server` walking skeleton (tools registered, query live on fixture data,
  feedback logged but policy-stubbed) may land early for smoke tests; final wiring is last.

## Out of build scope (external or deferred)

- The MCP client and the BYO LLM (Claude Desktop, local Qwen, etc.).
- Streamlit/Gradio UI wrapping LiteLLM (spec §2) — deferred to V2.
- Redistribution of the ratings dataset (CC-BY-NC-4.0): the repo ships code and derived
  build instructions, not the data.
