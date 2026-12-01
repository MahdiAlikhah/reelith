# Spec: local-state — V1

> Module `local-state` · Map: [capability-map.md](capability-map.md) · Shared
> conventions (commands, structure, code style, testing, base boundaries):
> [../SPEC.md](../SPEC.md) §7. This file adds only what is module-specific.

## Objective

One SQLite file (`data/user_state.db`, path overridable via `REELITH_STATE_DB`) holds
all user truth: watch events, feedback trajectory, the PPO-style policy vector, and
ingest bookkeeping. Consumed by `letterboxd-ingest` (writes), `mcp-server` (mask
reads, feedback writes), `rl-policy` (vector + trajectory). No other module touches
the DB file.

## Interface (provider contract)

`reelith.state.StateStore` — stdlib `sqlite3`, WAL mode, one connection guarded by a
`threading.Lock` (FastMCP may dispatch from worker threads):

```python
class StateStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None          # opens/migrates
    def upsert_watch_events(self, events: Iterable[WatchEvent]) -> IngestCounts
    def watched_film_ids(self) -> set[int]                                  # mask contract
    def recent_watches(self, limit: int = 5) -> list[dict]                   # resolved only
    def watch_history(self, limit: int = 50) -> list[dict]                   # incl. unresolved
    def add_to_history(self, film_id: int, slug: str, title: str) -> None   # reject_seen_it
    def append_feedback(self, fb: FeedbackEvent) -> int                     # trajectory id
    def policy_vector(self) -> np.ndarray | None                            # unpacks f64 blob
    def set_policy_vector(self, vec: np.ndarray, temp: float, updates: int) -> None
    def record_unresolved(self, slug: str, title: str, year: int | None) -> None
    def record_ingest_run(self, source: str, params: dict, counts: IngestCounts) -> None
```

`recent_watches` and `watch_history` differ in one way that matters:
`recent_watches` drops films with no `film_id` (they cannot anchor anything),
while `watch_history` keeps them with `film_id` null. A film the user watched
but the index never saw is still part of their history.

Records: `WatchEvent(film_id, slug, title, year, watched_date, rating, liked, source)`,
`FeedbackEvent(film_id, feedback_type, query_id, note)`, `IngestCounts(total, new, updated)`.

## Schema (pinned DDL)

```sql
CREATE TABLE schema_version(version INTEGER NOT NULL);
CREATE TABLE watch_event(
  id INTEGER PRIMARY KEY,
  film_id INTEGER,                -- NULL until resolved against the artifact sidecar
  slug TEXT NOT NULL,
  title TEXT NOT NULL,
  year INTEGER,
  watched_date TEXT,              -- ISO date; NULL when the film was only rated
  rating REAL,                     -- 0.5..5.0; NULL when only watched
  liked INTEGER NOT NULL DEFAULT 0,
  source TEXT NOT NULL,            -- 'scrape' | 'zip' | 'rss' | 'feedback'
  ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE UNIQUE INDEX ux_watch_event
  ON watch_event(slug, ifnull(watched_date,''), ifnull(rating,-1));   -- idempotent re-ingest
CREATE INDEX ix_watch_film ON watch_event(film_id);
CREATE TABLE rl_trajectory(
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL DEFAULT (datetime('now')),
  film_id INTEGER NOT NULL,
  feedback_type TEXT NOT NULL,     -- 'accept' | 'reject_seen_it' | 'reject_dislike'
  query_id TEXT, reward REAL, note TEXT
);
CREATE TABLE policy_state(
  id INTEGER PRIMARY KEY CHECK(id=1),
  vector BLOB NOT NULL,            -- packed float64 user vector
  exploration_temp REAL NOT NULL,
  update_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);
CREATE TABLE unresolved_film(
  slug TEXT PRIMARY KEY, title TEXT, year INTEGER,
  seen_count INTEGER NOT NULL DEFAULT 1, last_seen TEXT NOT NULL
);
CREATE TABLE tmdb_cache(key TEXT PRIMARY KEY, payload TEXT NOT NULL, cached_at TEXT NOT NULL);
CREATE TABLE ingest_run(
  id INTEGER PRIMARY KEY, source TEXT NOT NULL, params TEXT,
  started_at TEXT NOT NULL, finished_at TEXT, counts TEXT
);
```

The unified `watch_event` table (rating nullable) is deliberate: a film that appears
only in `ratings.csv` was still watched and must be masked. `schema_version` gates
future migrations.

## Legacy material (docs/legacy/reference-snippets.md — ingest.py)

- **Adopt:** `CREATE TABLE IF NOT EXISTS` pattern; slug extraction
  (`row['Letterboxd URI'].split('/')[-2]`); the real export column names.
- **Reject:** `init_db(force_rebuild=True)` inside ingest — re-ingesting would wipe
  `rl_trajectory` + `policy_state` (user data loss; violates idempotency, §7.8 #1).
- **Reject:** split `watch_history` / `explicit_ratings` tables — ratings-only films
  never entered `watch_history`, so they escaped hard-negative masking (spec §4).

## Testing

`tests/state/`: tmp-path + `:memory:` fixtures; upsert twice → `new == 0`; NULL-date
rows dedupe via the expression index; f64 blob round-trip survives reopen;
`add_to_history` makes the film appear in `watched_film_ids()`.

## Success criteria (maps to ../SPEC.md §7.8 #1, #4)

- Re-ingesting identical input changes nothing; counts report `new == 0`.
- `watched_film_ids()` is the single mask source consumed by the server.
- Policy blob and trajectory persist across process restarts.

## Boundaries (delta)

- Schema changes: ask first (spec §7.7). Nothing outside this module executes SQL.

## Out of scope (deferred)

- Multi-user tables, export/reporting queries, trajectory pruning policies.
