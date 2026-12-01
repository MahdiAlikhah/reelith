# System Specification: Local MCP Letterboxd Recommendation Agent

## 1. System Overview

This system is a locally hosted, offline-capable movie recommendation agent designed to interface with user-provided Letterboxd data. It bypasses Letterboxd's closed API by utilizing web scraping and local file ingestion. The architecture strictly decouples the natural language orchestration (handled by a Bring-Your-Own LLM) from the mathematical retrieval engine, ensuring low-latency execution and strict data privacy. The entire application is distributed as a Python Model Context Protocol (MCP) server wrapping a compiled Rust binary.

## 2. Core Architecture & Components

The system is partitioned into five distinct modules:

* **MCP Client (User Interface):** The front-end environment where the user interacts. This can be a standard MCP client like Claude Desktop, or a minimalist local Streamlit/Gradio UI wrapping LiteLLM.
* **Semantic Router (Bring-Your-Own LLM):** The language model (e.g., local `Qwen3.5-4B` or Claude 3.5 Sonnet) acts exclusively as a translation layer. It does not recommend movies; it parses conversational context into structured JSON parameters (mood, positive/negative anchors, filters) to pass to the MCP server.
* **MCP Server (Python Bridge):** A lightweight Python `stdio` server built using the official MCP SDK. It exposes standardized tools to the LLM and ferries parameters across the FFI boundary to the Rust backend.
* **Combinatorial Vector Engine (Rust/PyO3):** The bare-metal recommendation backend. It loads a pre-computed UMAP embedding space of the `titouann/letterboxd-140M-movies-ratings-2026` dataset. It handles hard-negative masking, calculates cosine similarities, and utilizes an $O(N \log N)$ Lehmer unranking algorithm to instantly retrieve top-k nearest neighbors.
* **Local State (SQLite):** An isolated database (`user_state.db`) stored on the user's machine tracking watch history, explicit ratings, and Reinforcement Learning (PPO) trajectory logs.

## 3. Data Ingestion Protocol

To maximize user convenience while ensuring an offline fallback, the system supports dual ingestion methods triggered via the `ingest_letterboxd_data` MCP tool:

* **Public URL Scraping (Primary):** The user provides only their Letterboxd username. The Python server concurrently scrapes `/{username}/films/diary/` and `/{username}/films/ratings/`, parsing the HTML DOM to extract movie slugs, watch dates, and heart/star ratings.
* **Local Archive Parsing (Fallback):** For private accounts or rate-limited environments, the user drops their exported Letterboxd `.zip` archive into the local `/data` directory. The system parses `diary.csv` and `ratings.csv` directly.

## 4. Mathematical Engine & Reinforcement Learning

The recommendation logic relies on hard mathematics rather than LLM hallucination, framing the interaction as a Markov Decision Process (MDP).

* **Handling Unrated Watch Histories:** If a user logs movies but provides no ratings or likes, the system calculates a flat, unweighted geometric centroid of all movies in their history to establish the baseline initial state ($S_0$). A film watched five years ago carries the exact same mathematical weight as one watched yesterday.
* **Trajectory Updates:** Because an unrated history yields a high-variance centroid, the local PPO policy prioritizes exploration. When the LLM surfaces initial candidates (e.g., probing if the user wants the atmospheric tension of *The Seventh Seal* or the isolation of *Pi*), the user's feedback is logged to the SQLite DB. The RL policy dynamically shifts the vector coordinates to collapse the variance and converge on the correct subspace.
* **Hard-Negative Masking:** The Rust engine queries the SQLite `watch_history` table to automatically mask out previously watched items before unranking candidates, ensuring no redundant recommendations occur unless explicitly requested.

## 5. Out-of-Vocabulary (OOV) Fallbacks

To address the "Item Cold-Start" problem when a user requests a movie not present in the pre-computed 140M embedding space:

* **Heuristic Vector Imputation:** The Python server queries a free metadata API (e.g., TMDB) to extract the missing film's director, genre, and cast. The Rust engine averages the embeddings of 3 to 5 known proxy movies sharing identical metadata to inject a temporary synthetic vector into the active session space.
* **Parametric Memory Bypass:** If the item cannot be mathematically imputed, the Rust engine returns a specific missing-anchor error to the LLM. The system prompt instructs the LLM to gracefully fall back on its own pre-trained parametric weights to satisfy the user's immediate query, acknowledging the gap in the vector index.

## 6. MCP Tool Definitions

The Python server exposes three core schemas to the LLM:

* **`ingest_letterboxd_data`**: Accepts either a `username` string or a `local_zip_path` string to initialize the SQLite state and RL weights.
* **`query_embedding_space`**: Accepts `positive_anchor_movies`, `negative_anchor_movies`, `semantic_mood`, and hard metadata filters (director, year, runtime). Returns the top-k movie IDs from the Rust engine.
* **`record_rl_feedback`**: Accepts the `movie_id` and a `feedback_type` (e.g., `accept`, `reject_seen_it`) to update the SQLite trajectory logs and adjust the PPO policy for the subsequent query.

---

## 7. V1 Addendum — Approved Decisions & Conventions (2026-11-30)

Status: approved by the project owner. Sections 1–6 above are the original system
specification and remain the architectural baseline, amended only where §7.1 says so.
Module-level detail lives in `spec/SPEC-<module>.md`; the approved decomposition is
`spec/capability-map.md`.

### 7.1 Decision record

| # | Question | Resolution |
|---|---|---|
| 1 | Capability map (7 modules, build order) | **Approved** — see `spec/capability-map.md` |
| 2 | Embedding provenance | **2a** — this project builds the space. Pipeline: ALS collaborative filtering on the ratings matrix → UMAP reduction (~64-d) → binary artifact. Verified at dev scale on `titouann/letterboxd-10m-movies-ratings-2025`; the full-145M command is documented but not gated (the 140M dataset ships no embeddings). |
| 3 | Top-k algorithm | **3c (hard requirement)** — UMAP embeddings are ordered along a Hilbert space-filling curve into a 1D sequence; a Fenwick-tree Lehmer unranking engine samples permutations/subsets over that sequence, replacing a greedy max-heap top-k as the default retrieval mode. Formalized in `spec/SPEC-vector-engine.md` (main review item). A `greedy` baseline mode is retained for tests and A/B comparison only. **Formalization approved 2026-11-30:** score-weighted top-m region (m=50) → Hilbert order → weighted Fenwick/Lehmer draws (w = exp(score/τ), τ=0.07); 1-bit/dim u64 Hilbert key approved as a V1 optimization. |
| 4 | RL scope | **4a** — minimal PPO-style coordinate-update policy in Python/numpy. Full PPO, GAE, value nets, and Stable-Baselines3 are out of V1; the `Policy` interface is swappable for a V2 drop-in. |
| 5 | OOV | **5a** — TMDB imputation with `TMDB_API_KEY`, online-only; offline or unresolvable falls through to the structured parametric-bypass error. |
| 6 | `semantic_mood` | **6b** — parameter REMOVED from `query_embedding_space` (amends §6). The BYO LLM translates moods strictly into anchor movies (system-prompt contract, e.g. "cynical" → *Fight Club*, *Nightcrawler*); the Rust kernel stays text-free. |

### 7.2 Tech stack

- Python 3.11+ managed by uv; build backend maturin.
- Runtime (Python): official `mcp` SDK (FastMCP, stdio transport), numpy, pyarrow,
  huggingface_hub, httpx, beautifulsoup4 + lxml, `implicit` (ALS), `umap-learn`;
  stdlib sqlite3/csv/zipfile.
- Runtime (Rust): stable toolchain, PyO3 (plain lists/Vec cross the FFI — no numpy
  crate needed at our sizes), memmap2 (the kernel's single permitted `unsafe`),
  rand (seeded `StdRng` only — determinism is a success criterion). The kernel
  performs no I/O beyond memory-mapping the embedding artifact.
- Dev/test: pytest, ruff, cargo test/clippy/rustfmt.

### 7.3 Commands

```
uv sync                                          # install env + build Rust extension
uv run maturin develop                            # rebuild Rust ext after crate edits (dev loop)
uv run maturin build --release -o dist/           # release wheel
uv run pytest -q                                  # all Python tests
uv run ruff check . && uv run ruff format --check .
cargo test --workspace && cargo clippy --workspace --all-targets -- -D warnings
uv run python -m reelith.prep build --dataset titouann/letterboxd-10m-movies-ratings-2025 --outdir data/artifacts/dev --seed 42
uv run python -m reelith.prep fixture --outdir fixtures/toy    # deterministic toy fixture
uv run python -m reelith.server                   # MCP stdio server (dev: set REELITH_ARTIFACT_DIR=fixtures/toy)
```

Full-145M build command: documented in `docs/FULL-BUILD.md` (not a gated criterion).

### 7.4 Project structure

```
SPEC.md, spec/            → this spec + capability map + module specs
tasks/                    → plan.md + todo.md (Phase 2 artifacts)
pyproject.toml            → uv project, maturin backend, deps
Cargo.toml                → cargo workspace
crates/reelith-engine/     → PyO3 kernel (extension module: reelith_engine)
src/reelith/
  server.py               → FastMCP stdio entry + tool schemas
  artifact.py             → artifact triplet loader (shared contract)
  state.py                → StateStore (local-state)
  ingest/                 → scraper.py, archive.py, resolve.py, models.py
  prep/                   → __main__.py (CLI), als.py, umap_reduce.py, hilbert.py, export.py
  rl.py                   → PPO-style Policy
  oov.py                  → OOV resolver + TMDB client + session registry
  prompts.py              → system-prompt constant for the BYO LLM
data/                     → gitignored: user_state.db, zips, artifacts, raw parquet cache
fixtures/                 → committed toy fixtures (embeddings, sidecar, HTML pages, zip)
tests/                    → mirrors src layout: tests/{state,prep,engine,ingest,rl,oov,server}/
docs/                     → client registration snippets, FULL-BUILD.md, SYSTEM-PROMPT.md
```

### 7.5 Code style

Python (ruff-formatted, line length 100, `from __future__ import annotations`, full
type hints, dataclasses for records, no star imports, module docstrings):

```python
from __future__ import annotations

import numpy as np
from dataclasses import dataclass


def build_query(positives: np.ndarray, negatives: np.ndarray | None) -> np.ndarray:
    """Return a unit query vector from anchor embeddings."""
    q = positives.mean(axis=0)
    if negatives is not None and len(negatives):
        q = q - 0.5 * negatives.mean(axis=0)
    return q / np.linalg.norm(q)
```

Rust (rustfmt defaults, `///` docs on public items, `PyResult` everywhere, clippy
clean with `-D warnings`, no `unsafe` in kernel code, snake_case).

### 7.6 Testing strategy

- pytest for all Python modules; `cargo test` for the Rust kernel; pytest-over-FFFI
  integration tests for the engine using the committed toy fixture.
- No network in any test: scraping is tested against recorded HTML fixtures via a
  fake transport; TMDB via a fake client; SQLite via tmp files / `:memory:`.
- All sampling paths are seed-deterministic; tests pin exact expected outputs on the
  toy fixture and property-test invariants (subset, distinctness, mask compliance).
- Coverage target: ≥ 80% line coverage on `src/reelith` logic modules
  (state, rl, oov, ingest, prep, server); engine covered by cargo tests + FFI tests.

### 7.7 Boundaries

- **Always:** run ruff + pytest + cargo tests before every commit; validate every MCP
  tool input at the server boundary; seed all sampling; keep user data out of git;
  record ingest provenance (`source`) on every watch event.
- **Ask first:** new runtime dependencies (including torch/SB3); changes to the
  `user_state.db` schema; changes to the artifact binary format (bump version);
  changes to the MCP tool schemas (LLM-facing contract); raising scrape rate above
  1 req/s.
- **Never:** commit anything under `data/` (user state, archives, artifacts, raw
  dataset); make live HTTP requests in tests; commit a TMDB key or any secret;
  hand-edit generated artifacts; bypass the watched-mask without the explicit
  `include_watched` tool parameter.

### 7.8 V1 success criteria

1. `ingest_letterboxd_data(local_zip_path=…)` on a fixture archive populates history
   and ratings; re-ingesting the same archive changes nothing (idempotent).
2. Username ingestion against recorded HTML fixtures yields the same normalized rows
   as the equivalent zip path; the rate limiter enforces ≥ 1 s spacing between requests.
3. `query_embedding_space` returns k distinct, unwatched, filter-compliant results,
   deterministic under a pinned seed, p95 < 100 ms end-to-end on the real 159k×64
   artifact; on the toy fixture, `greedy` mode equals the numpy brute-force top-k exactly.
4. `record_rl_feedback(accept)` measurably shifts subsequent rankings toward the
   accepted film; an unrated history initializes at the flat unweighted centroid S₀
   (spec §4) with exploration temperature decaying as feedback accrues.
5. OOV: an imputable unknown title participates via a synthetic vector (normalized
   mean of ≥ 3 proxy films); a non-imputable title (or offline/no-key) returns a
   structured `missing_anchors` result. Both paths tested.
6. An MCP client session over stdio (official SDK client) can call all three tools and
   receive schema-valid responses.
7. With the network blocked: zip ingest + query + feedback all pass (OOV returns the
   bypass result).
8. `embedding-prep` completes reproducibly at dev scale (structural invariants:
   shapes, unit norms, unique Hilbert ranks, ≥ 95 % slug resolution smoke); the toy
   fixture is byte-deterministic; the full-145M command is documented in `docs/FULL-BUILD.md`.

### 7.9 Out of scope (deferred to V2)

- Stable-Baselines3/torch policy swap (interface reserved in `spec/SPEC-rl-policy.md`).
- Streamlit/Gradio client UI wrapping LiteLLM.
- Multi-user state; transports other than stdio.
- Full-145M embedding build as a gated acceptance criterion.
- Ingestion of watchlists/lists beyond diary + ratings.
- Uniform full-space exploration sampling as a retrieval mode (pure RL action-space
   polling) — see Open Questions in `spec/SPEC-vector-engine.md`.
