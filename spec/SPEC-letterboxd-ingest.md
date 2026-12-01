# Spec: letterboxd-ingest — V1

> Module `letterboxd-ingest` · Map: [capability-map.md](capability-map.md) · Shared
> conventions: [../SPEC.md](../SPEC.md) §7.

## Objective

Two paths, one normalized output (`watch_event` rows via `local-state`): concurrent
scraping of a public profile (`/{username}/films/diary/` + `/films/ratings/`, spec §3)
and deterministic `.zip` parsing. Resolves slugs to artifact film ids where possible.

## Interface

```python
ingest_from_username(username: str, *, state: StateStore, artifact: Artifact,
                     max_pages: int = 100, rate: float = 1.0,
                     fetch: Fetcher | None = None) -> IngestResult
ingest_from_zip(zip_path: Path, *, state: StateStore, artifact: Artifact) -> IngestResult
# IngestResult: source, counts, unresolved: list[UnresolvedFilm] (capped for tool output)
```

- **Scraper:** httpx + asyncio; diary and ratings fetched concurrently behind one
  shared rate limiter (default ≥ 1 s spacing + jitter, per-host); pagination
  `/page/N/` until 404/empty or `max_pages`. Parse with beautifulsoup4+lxml:
  slug from poster link, title/year from data attributes, rating from the
  `rated-N` class (N = 2 × stars), hearts from the like icon. Parsing rules are
  pinned to recorded fixture DOM; unexpected structures raise with row context —
  never silent drops.
- **Zip:** stdlib `zipfile` + `csv`; `diary.csv` (Date, Name, Year, Letterboxd URI,
  Rating, …) and `ratings.csv` (Name, Year, Letterboxd URI, Rating). Ratings-only
  films become watch events with NULL `watched_date` (they were watched — they must mask).
- **Resolution:** slug → sidecar `film_id` (exact slug → normalized title+year →
  else `unresolved_film` row). No guessing beyond normalized-title match.

## Legacy material (docs/legacy/reference-snippets.md — ingest.py)

- **Adopt:** slug extraction (`URI.split('/')[-2]`), export column names,
  `CREATE TABLE IF NOT EXISTS` idempotent-DDL habit (at StateStore init, not per ingest).
- **Fix:** decode with `utf-8-sig` — Letterboxd exports carry a BOM; plain utf-8
  leaves `\ufeff` on the first DictReader key and every first-column lookup fails.
- **Reject:** `force_rebuild=True` on ingest (destroys trajectory/policy — data loss);
  the ratings-only table split (masked-film leak, see SPEC-local-state).

## Testing

`tests/ingest/`: recorded HTML fixtures (2 diary pages + terminal 404, 2 ratings
pages) driven through a fake `Fetcher`; zip fixture built in-test; rate limiter
asserted with a monkeypatched clock; idempotency; unresolved recording. **No live
HTTP in any test** — live scraping happens only when the user runs the tool.

## Success criteria (maps to ../SPEC.md §7.8 #1–2)

- Scraped fixtures and the equivalent zip produce identical normalized rows.
- Rate limiter enforces ≥ `rate` spacing between requests to letterboxd.com.
- Re-ingest is idempotent through StateStore's unique index.

## Boundaries (delta)

- Never commit downloaded pages of real users; scrape only user-initiated, public
  pages, politely rate-limited (raising above 1 req/s is ask-first).

## Out of scope (deferred)

- Watchlists, lists, reviews; auth-walled profiles (zip is the fallback for those).

## Open questions

- None blocking.
- **Fixture provenance (implemented 2026-11-30):** the HTML fixtures in
  `tests/ingest/fixtures_html.py` reproduce Letterboxd's documented markup
  conventions but were **not recorded from the live site** — this build
  environment has no network. They are a parser contract, not proof of the
  current DOM. When live access exists, capture one real page of each type and
  reconcile; `tests/ingest/test_ingest.py` will then validate against reality.
  The parser fails loudly on unexpected structure rather than dropping rows, so
  a DOM change surfaces as a `ScrapeError` instead of silent data loss.
- **Dedupe rule (implemented):** a film present in both `diary.csv` and
  `ratings.csv` yields one event — the dated diary row. The undated ratings row
  is dropped for films the diary already covers. Rewatches (same slug, different
  date) remain distinct events.
