# Spec: mcp-server — V1

> Module `mcp-server` · Map: [capability-map.md](capability-map.md) · Shared
> conventions: [../SPEC.md](../SPEC.md) §7.

## Objective

The only LLM-facing surface: a FastMCP stdio server (official `mcp` SDK) exposing
the three tools from spec §6 (as amended by decision 6b), wiring
state/ingest/engine/policy/OOV, and shipping the system prompt that governs the
BYO LLM. It never talks to an LLM itself — the client (Claude Desktop et al.) is external.

## Tool schemas (LLM-facing contract — changes are ask-first)

```
ingest_letterboxd_data(username: str | None, local_zip_path: str | None, max_pages: int = 100)
  → {source, total_events, new_events, unresolved: [{slug,title,year} ≤ 10],
     policy_initialized: bool}
  Exactly one of username/local_zip_path (validation error otherwise).
  On success: Policy.initialize_from_history.

query_embedding_space(
  positive_anchor_movies: list[str], negative_anchor_movies: list[str] = [],
  k: int = 10, director: str | None, year_min: int | None, year_max: int | None,
  runtime_max_minutes: int | None, include_watched: bool = False, seed: int | None)
  → {results: [{film_id, slug, title, year, score}],
     missing_anchors: [{title, reason}], region_size, mode}
  Anchors are titles; resolution = Artifact + OOV resolver. Synthetic (imputed)
  anchors participate in the query vector. Unresolvable → missing_anchors.
  semantic_mood is REMOVED (decision 6b): moods are the LLM's job, expressed as anchors.

record_rl_feedback(movie_id: int,
  feedback_type: "accept" | "reject_seen_it" | "reject_dislike", note: str | None)
  → {policy_updated: bool, exploration_temperature, update_count}
```

## System prompt (deliverable: `reelith/prompts.py::SYSTEM_PROMPT`, mirrored in docs/)

Content requirements: (a) the LLM is a semantic router — translate moods into anchor
movies (e.g. "cynical" → *Fight Club*, *Nightcrawler*), never invent recommendations
itself; (b) always ground answers in `query_embedding_space` results; (c) on
`missing_anchors`, fall back to parametric knowledge but acknowledge the item is
outside the local vector index (spec §5); (d) after presenting candidates, offer the
feedback loop (`record_rl_feedback`); (e) onboarding: ask for username or zip drop.

## Wiring

Startup: load artifact (`REELITH_ARTIFACT_DIR`), `Engine.open` (+ hilbert ranks),
`StateStore`, `Policy`, OOV `Resolver` — fail fast with actionable errors (e.g.,
"no artifact at …; run `python -m reelith.prep build …`"). Per query: resolve anchors →
`Policy.build_query` → metadata filter rows → `watched_film_ids()` mask →
`engine.query` (temperature from policy). Client registration snippets → `docs/`.

## Legacy material (docs/legacy/reference-snippets.md)

- **Reject:** `litellm` dependency — the server never calls an LLM; the
  Streamlit/LiteLLM wrapper is V2 (deferred). **Reject:** `sqlite3` as a pip
  dependency — it is stdlib; the legacy line breaks `uv sync`.

## Testing

`tests/server/`: in-process MCP client session (official SDK client over stdio
pipes) against the toy fixture — all three tools happy paths; error paths
(both/neither ingest args; unknown anchor offline → `missing_anchors`; feedback →
`policy_updated`).

## Success criteria (maps to ../SPEC.md §7.8 #1–7)

- A real MCP client session completes ingest(zip fixture) → query → feedback with
  schema-valid responses; offline, the same flow passes with OOV degrading to
  `missing_anchors`.

## Boundaries (delta)

- Tool schema changes: ask first. No transports beyond stdio in V1.

## Out of scope (deferred)

- Streamlit/Gradio + LiteLLM client; HTTP/SSE transports; auth.

## Open questions

- None blocking.
