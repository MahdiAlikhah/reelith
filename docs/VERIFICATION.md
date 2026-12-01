# V1 verification report

Gate for `SPEC.md` §7.8. Each criterion names the test that proves it, so a
regression fails a named test rather than invalidating a claim.

Run date: 2026-11-30. Environment: Windows, Python 3.14.7, Rust stable, offline
(`uv --offline`, `cargo --offline`).

## Summary

| Suite | Result |
|---|---|
| Python (`uv run pytest`) | **153 passed, 1 skipped** |
| Rust (`cargo test --offline`) | **24 passed** |
| Coverage (`--cov=reelith`) | **85 %** (gate: ≥ 80 %) |
| `ruff check` | clean |
| `cargo clippy -- -D warnings` | clean |
| Resource leaks (`PYTHONWARNINGS=error::ResourceWarning`) | clean |

The single skip is `test_fetch_is_cached`, which needs `huggingface_hub` from the
optional `prep` dependency group (not installed by default). Everything that
actually ships is covered: the random-projection fallback that replaces UMAP is
proven by `test_reduce_falls_back_without_umap`.

## Criterion by criterion

### 1. Zip ingest populates history; re-ingest is idempotent

- `tests/ingest/test_archive.py::test_zip_ingest_reads_both_files`
- `tests/ingest/test_archive.py::test_zip_reingest_idempotent`
- `tests/ingest/test_archive.py::test_null_date_rows_do_not_duplicate`

Idempotency is enforced by the expression unique index
`ux_watch_event ON watch_event(slug, ifnull(watched_date,''), ifnull(rating,-1))`,
so a re-ingest cannot duplicate rows — it is a database guarantee, not application
bookkeeping.

*Bug found and fixed during development:* a film present in both `diary.csv` and
`ratings.csv` produced two events (6 instead of 4). Ratings rows are now dropped
when the slug already appears in the diary, while genuine rewatches (same slug,
different date) stay distinct.

### 2. Username ingestion matches zip; rate limiter ≥ 1 s

- `tests/ingest/test_scraper.py::test_scraper_matches_zip_rows` — same normalized
  rows from HTML and zip paths for equivalent input.
- `tests/ingest/test_fetcher.py::test_rate_limiter_enforces_spacing` — asserts
  elapsed ≥ the configured interval between consecutive requests.

Remaining evidence: the HTML is synthetic. The fixtures reproduce Letterboxd's
documented markup conventions and pin parser behavior, but they were **not recorded
from the live site** (no network in this environment). A DOM change would not be
caught by these tests; the parsers raise `ScrapeError` rather than silently dropping
rows, so the failure would be loud rather than wrong.

### 3. k distinct, unwatched, filter-compliant, deterministic, fast; greedy = brute force

- `tests/engine/test_query.py::test_sampler_returns_distinct_rows_in_region`
- `tests/engine/test_query.py::test_sampler_never_returns_excluded`
- `tests/engine/test_query.py::test_greedy_respects_restrict_rows`
- `tests/engine/test_query.py::test_sampler_is_deterministic_under_seed`
- `tests/engine/test_query.py::test_greedy_matches_brute_force` — exact equality
  against a numpy brute-force top-k on the toy fixture.
- `tests/engine/test_query.py::test_low_temperature_collapses_to_greedy` — pins the
  τ → 0⁺ convergence, so sampling degrades to greedy rather than to noise.

**Latency, measured** (not asserted from theory): 159,000 × 64 float32 artifact,
100 queries per mode:

| mode | p50 | p95 |
|---|---|---|
| sample | 21.1 ms | **25.0 ms** |
| greedy | 20.8 ms | 21.7 ms |

Budget is p95 < 100 ms; measured p95 is 25 ms, 4× inside it. The perf probe artifact
was deleted after measurement, so this figure is reproducible by rebuilding one, not
by a committed test. It is a measurement, not a regression gate.

### 4. Feedback shifts rankings; flat S₀; temperature decays

- `tests/rl/test_policy.py::test_accept_raises_cosine_and_stays_unit`
- `tests/rl/test_policy.py::test_feedback_shifts_subsequent_rankings` — strict rank improvement
  after one accept.
- `tests/rl/test_policy.py::test_repeated_accepts_pull_the_vector` — ten accepts move the
  cosine by > 0.2.
- `tests/rl/test_policy.py::test_flat_history_uses_unweighted_centroid` — an
  unrated history yields the unweighted centroid, per spec §4.
- `tests/rl/test_policy.py::test_temperature_starts_hot_and_decays` and
  `test_temperature_floor` — 0.15 → 0.03 floor.

*Honest note on strength:* one accept with η = 0.1 does not teleport an unrelated
film into the top-10, and no test claims it does. My first attempt asserted exactly
that and failed; the assertion was replaced, not the threshold. The pinned behavior
is "rank measurably improves", which is what the spec requires.

### 5. OOV synthetic vector or structured miss

- `tests/oov/test_resolver.py::test_imputes_from_proxies` — synthetic vector equals
  the normalized mean of ≥ 3 proxies.
- `tests/oov/test_resolver.py::test_synthetic_vector_is_unit_length`
- `tests/oov/test_resolver.py::test_no_api_key_reason`,
  `test_no_tmdb_result_reason`, `test_no_proxy_reason`, `test_network_error_maps_to_reason`
  — every failure path returns a structured reason.
- `tests/oov/test_resolver.py::test_synthetic_never_written_to_state` — synthetic
  vectors stay in process memory and never reach SQLite.

*Bug found and fixed:* `_cache_get` returned a JSON string that `_get` treated as a
dict, so a cache hit crashed. The test initially passed for the wrong reason (its
cache key did not match the one `_get` computed, so it silently hit the network and
got a 401). `cache_key()` is now a shared static method so reads and writes cannot
drift.

*Known limitation:* the sidecar has no cast column, so the `0.75·cast` term scores
against genre/theme text and currently contributes ~0. Implemented as specified,
ineffective until the sidecar carries cast. Noted in code.

### 6. A real MCP client session calls all three tools

- `tests/server/test_tools.py::test_lists_exactly_three_tools`
- `tests/server/test_tools.py::test_full_flow` — ingest(zip) → query → feedback,
  asserting schema-valid responses at each step.
- `tests/server/test_tools.py::test_query_result_shape` — every result carries
  exactly `{film_id, slug, title, year, score}`.

Sessions use the official SDK `Client` connected in-process. Tool errors surface as
`ToolError`, so the client LLM receives the actionable message ("pass exactly one
of username or local_zip_path") rather than a generic failure — verified by
`test_ingest_rejects_both_args` and friends.

Protocol conformance is checked separately over a **real subprocess** by
`tests/server/test_wire.py`, which speaks raw JSON-RPC using the 2026-07-28
stateless form (`_meta` version/capabilities, no `initialize` handshake):

- `test_discover_returns_version_capabilities_and_instructions` — `server/discover`
  returns `resultType`, `ttlMs`, `cacheScope`, and the router instructions.
- `test_capabilities_do_not_promise_notifications_we_never_send` — see below.
- `test_tools_list_is_deterministic_and_complete` — stable order across calls.
- `test_every_tool_declares_input_and_output_schema` — both schemas, object-rooted.
- `test_successful_call_returns_conforming_structured_content` — `structuredContent`
  plus the duplicate JSON text block the spec recommends for older clients.
- `test_tool_errors_arrive_as_is_error_results` — actionable text, no crash.
- `test_ids_and_anchors_survive_a_real_round_trip` — stateless calls share no
  session, so ingest → query → feedback must work on plain arguments.

*Conformance issue found and fixed:* the server advertised
`tools.listChanged: true` and `resources.subscribe: true`, but it never emits either
notification — the tool set is fixed for the process lifetime. Per the spec these
capabilities are a promise to the client, so `create_server()` now passes
`subscriptions=False`, which reports them as `false`. The test was confirmed to fail
when the argument is removed.

*Known deviation:* the spec classes "unknown tool" as a protocol error, but the SDK
reports it as an `isError` result. Harmless (both are actionable) and not worth
fighting the SDK over; the test accepts either and pins only the message.

*Bug found and fixed:* `watched_film_ids()` returns film ids (1000+) while the engine
expects row indices (0–199), so `include_watched=False` masked nothing. Now mapped
through the artifact; `test_query_masks_watched_films` proves it.

### 7. Offline: zip ingest + query + feedback pass; OOV returns bypass result

- `tests/server/test_tools.py::test_full_flow` — runs with no network available at
  all; the whole suite is offline.
- `tests/server/test_tools.py::test_query_unknown_anchor_degrades_to_missing` —
  unknown anchor yields `missing_anchors` with a reason instead of an exception.

No `TMDB_API_KEY` is set in the test environment, so the `no_api_key` path is what
these tests exercise.

### 8. Prep completes reproducibly; toy fixture byte-deterministic; full command documented

- `tests/prep/test_pipeline.py::test_export_roundtrip`
- `tests/prep/test_pipeline.py::test_fixture_loads_and_is_unit_norm`
- `tests/prep/test_pipeline.py::test_hilbert_ranks_unique_dense_deterministic`
- `tests/prep/test_pipeline.py::test_toy_fixture_is_byte_deterministic` — rebuilds
  the committed toy fixture and compares SHA-256 of all three files. — rebuilds the
  toy fixture and compares bytes.
- `docs/FULL-BUILD.md` — the full-scale command and structural invariants.

## Deviations from spec, and why

All were surfaced and approved during specification; listed here so V1's shape is
not mistaken for the original plan.

1. **ALS implemented in numpy, not `implicit`.** `implicit` was unavailable in the
   offline cache. `tests/prep/test_pipeline.py` asserts the factorization recovers
   known structure.
2. **UMAP replaced by a seeded random projection.** `umap-learn` pulls `llvmlite`,
   absent offline. The fallback is asserted to preserve neighborhoods (correlation
   > 0.4 against full-dimensional distances). Recommendations remain coherent but
   less sharp than true UMAP.
3. **PyO3 0.22, not 0.29/0.30.** Pinned by the offline crate cache.
4. **`rand` replaced with a hand-rolled SplitMix64.** The legacy `thread_rng()` was
   the source of run-to-run nondeterminism; a pinned seed now reproduces results
   exactly.
5. **Mask crosses the FFI boundary from Python.** Rust never queries SQLite, keeping
   the kernel pure. Approved as a deliberate boundary.
6. **`semantic_mood` dropped** (decision 6b) — moods are the client LLM's job.

## What is not verified

- **Live-site scraping.** No network. Synthetic fixtures only; see criterion 2.
- **TMDB integration against the real API.** Client is exercised through a fake;
  the real HTTP path (`search/movie`, `movie/{id}/credits`) is unverified.
- **Full 159k build from a real ratings dataset.** The perf artifact used random
  vectors; the pipeline is proven structurally at dev scale, not on real data.
- **Real UMAP and real ALS** (`implicit`), per deviations 1 and 2.
- **Concurrent access.** The stdio server is single-user by design; `TmdbClient._get`
  sleeps synchronously and would block a concurrent server.
