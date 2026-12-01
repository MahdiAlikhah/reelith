# Spec: oov-fallback — V1

> Module `oov-fallback` · Map: [capability-map.md](capability-map.md) · Shared
> conventions: [../SPEC.md](../SPEC.md) §7.

## Objective

Spec §5: when a title is not in the local vector index (ingest leftovers or LLM
anchors), either impute a temporary synthetic vector from 3–5 known proxy films
(TMDB metadata, decision 5a) or surface the structured parametric-bypass result.

## Interface

```python
class Resolver:
    def __init__(self, artifact: Artifact, engine: Engine, tmdb: TmdbClient) -> None
    def resolve(self, title: str, year: int | None = None) -> ResolvedAnchor
# ResolvedAnchor: row (int) | synthetic (list[float], provenance: list[film_id])
# raises MissingAnchor(title, reason ∈ {no_api_key, network, no_tmdb_result, no_proxy})
```

## Flow (pinned)

1. Sidecar match: exact slug → normalized title (+year disambiguation) → fuzzy ≥ 0.9.
   Hit → return the row; miss → continue.
2. TMDB `search/movie` (title, year) via httpx — `TMDB_API_KEY` from env, ≤ 3 req/s,
   responses cached in `local-state.tmdb_cache` (90-day TTL). Extract director,
   genres, top-3 cast, decade.
3. Proxy selection over the sidecar: score = `2·director + genre_overlap +
   0.75·cast_overlap + 0.5·decade`; take top 3–5. Fewer than 3 → retry relaxed
   (genres + decade only); still none → `MissingAnchor(no_proxy)`.
4. `engine.impute(proxy_rows)` → synthetic vector. Stored in a **process-lifetime
   session registry** keyed by title — used for query composition this session,
   never written to the artifact or SQLite (spec §5: "temporary synthetic vector").
5. No key / network error / no TMDB result → `MissingAnchor` — the server returns it as a
   `missing_anchors` entry so the BYO LLM falls back to parametric memory.

## Testing

`tests/oov/`: fake `TmdbClient` with recorded payloads; synthetic vector equals the
numpy normalized mean of proxies; proxy scoring on a hand-built sidecar; no-key path;
cache hit makes no second HTTP call. No network in tests.

## Success criteria (maps to ../SPEC.md §7.8 #5, #7)

- Imputable title participates via synthetic vector (normalized mean of ≥ 3 proxies);
  non-imputable/offline returns the structured reason; both paths tested.

## Boundaries (delta)

- Only `search/movie` + `movie/{id}/credits` endpoints; the API key is never logged
  or persisted outside env/cache keys; synthetic vectors are session-only.

## Out of scope (deferred)

- Other metadata providers; persisting synthetic vectors across sessions;
  fuzzy matching below 0.9.

## Open questions

- None blocking.
