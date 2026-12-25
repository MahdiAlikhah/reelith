"""SQLite-backed local state: watch history, feedback trajectory, policy vector."""

from __future__ import annotations

import re
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
DEFAULT_PROFILE = "default"
PROFILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def normalize_profile(name: str | None) -> str:
    """Validate and normalize a profile name (`None`/blank -> `'default'`)."""
    cleaned = (name or "").strip().lower()
    if not cleaned or cleaned == DEFAULT_PROFILE:
        return DEFAULT_PROFILE
    if not PROFILE_RE.match(cleaned):
        raise ValueError(
            f"invalid profile name {name!r}; use 1-64 letters, digits, hyphens, or underscores"
        )
    return cleaned

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version(version INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS watch_event(
  id INTEGER PRIMARY KEY,
  film_id INTEGER,
  slug TEXT NOT NULL,
  title TEXT NOT NULL,
  year INTEGER,
  watched_date TEXT,
  rating REAL,
  liked INTEGER NOT NULL DEFAULT 0,
  source TEXT NOT NULL,
  ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_watch_event
  ON watch_event(slug, ifnull(watched_date,''), ifnull(rating,-1));
CREATE INDEX IF NOT EXISTS ix_watch_film ON watch_event(film_id);
CREATE TABLE IF NOT EXISTS rl_trajectory(
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL DEFAULT (datetime('now')),
  film_id INTEGER NOT NULL,
  feedback_type TEXT NOT NULL,
  query_id TEXT,
  reward REAL,
  note TEXT
);
CREATE TABLE IF NOT EXISTS policy_state(
  id INTEGER PRIMARY KEY CHECK(id=1),
  vector BLOB NOT NULL,
  exploration_temp REAL NOT NULL,
  update_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS unresolved_film(
  slug TEXT PRIMARY KEY,
  title TEXT,
  year INTEGER,
  seen_count INTEGER NOT NULL DEFAULT 1,
  last_seen TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tmdb_cache(
  key TEXT PRIMARY KEY,
  payload TEXT NOT NULL,
  cached_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ingest_run(
  id INTEGER PRIMARY KEY,
  source TEXT NOT NULL,
  params TEXT,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  counts TEXT
);
CREATE TABLE IF NOT EXISTS watchlist_item(
  slug TEXT PRIMARY KEY,
  film_id INTEGER,
  title TEXT NOT NULL,
  year INTEGER,
  added_date TEXT,
  source TEXT NOT NULL,
  ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS ix_watchlist_film ON watchlist_item(film_id);
CREATE TABLE IF NOT EXISTS profile_watch(
  profile TEXT NOT NULL,
  film_id INTEGER,
  slug TEXT NOT NULL,
  title TEXT NOT NULL,
  year INTEGER,
  watched_date TEXT,
  rating REAL,
  liked INTEGER NOT NULL DEFAULT 0,
  source TEXT NOT NULL,
  ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_profile_watch
  ON profile_watch(profile, slug, ifnull(watched_date,''), ifnull(rating,-1));
CREATE INDEX IF NOT EXISTS ix_profile_watch_film ON profile_watch(profile, film_id);
CREATE TABLE IF NOT EXISTS profile_watchlist(
  profile TEXT NOT NULL,
  slug TEXT NOT NULL,
  film_id INTEGER,
  title TEXT NOT NULL,
  year INTEGER,
  added_date TEXT,
  source TEXT NOT NULL,
  ingested_at TEXT NOT NULL DEFAULT (datetime('now')),
  PRIMARY KEY (profile, slug)
);
CREATE INDEX IF NOT EXISTS ix_profile_watchlist_film ON profile_watchlist(profile, film_id);
"""


@dataclass(frozen=True)
class WatchEvent:
    """One film the user has watched. `film_id` is None until resolved."""

    film_id: int | None
    slug: str
    title: str
    year: int | None = None
    watched_date: str | None = None
    rating: float | None = None
    liked: bool = False
    source: str = "zip"


@dataclass(frozen=True)
class WatchlistItem:
    """One film on the user's watchlist. `film_id` is None until resolved."""

    film_id: int | None
    slug: str
    title: str
    year: int | None = None
    added_date: str | None = None
    source: str = "zip"


@dataclass(frozen=True)
class FeedbackEvent:
    film_id: int
    feedback_type: str
    query_id: str | None = None
    reward: float | None = None
    note: str | None = None


@dataclass(frozen=True)
class IngestCounts:
    total: int
    new: int
    updated: int


class StateStore:
    """Single-user local state. One connection, serialized by a lock."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._path = str(db_path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._path, check_same_thread=False)
        try:
            self._conn.row_factory = sqlite3.Row
            if self._path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._ensure_version()
            self._conn.commit()
        except BaseException:
            # A failed open must not leak the handle, or a retry cannot reopen it.
            self._conn.close()
            raise

    def _ensure_version(self) -> None:
        row = self._conn.execute("SELECT version FROM schema_version").fetchone()
        if row is None:
            self._conn.execute("INSERT INTO schema_version(version) VALUES (?)", (SCHEMA_VERSION,))
        elif row["version"] != SCHEMA_VERSION:
            raise RuntimeError(
                f"user_state.db schema v{row['version']} != expected v{SCHEMA_VERSION}; "
                "migrate or delete the database to rebuild."
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def for_profile(self, profile: str | None = None):
        """Return a state handle scoped to `profile` (default returns `self`)."""
        prof = normalize_profile(profile)
        return self if prof == DEFAULT_PROFILE else _ProfileStateView(self, prof)

    def list_profiles(self) -> list[str]:
        """Sorted names of stored friend/partner profiles (excluding `'default'`)."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT DISTINCT profile FROM profile_watch
                UNION
                SELECT DISTINCT profile FROM profile_watchlist
                ORDER BY profile
                """
            ).fetchall()
        return [str(r["profile"]) for r in rows]

    def upsert_watch_events(
        self, events: Iterable[WatchEvent], *, profile: str = DEFAULT_PROFILE
    ) -> IngestCounts:
        """Insert watch events; duplicates (same slug/date/rating) are no-ops.

        Idempotent by design: re-ingesting the same archive must never rewrite
        or rebuild the database (the legacy prototype wiped RL state here).
        """
        prof = normalize_profile(profile)
        total = new = 0
        with self._lock:
            cur = self._conn.cursor()
            for ev in events:
                total += 1
                if prof == DEFAULT_PROFILE:
                    cur.execute(
                        """
                        INSERT INTO watch_event
                          (film_id, slug, title, year, watched_date, rating, liked, source)
                        VALUES (?,?,?,?,?,?,?,?)
                        ON CONFLICT(slug, ifnull(watched_date,''), ifnull(rating,-1)) DO NOTHING
                        """,
                        (
                            ev.film_id,
                            ev.slug,
                            ev.title,
                            ev.year,
                            ev.watched_date,
                            ev.rating,
                            int(ev.liked),
                            ev.source,
                        ),
                    )
                else:
                    cur.execute(
                        """
                        INSERT INTO profile_watch
                          (profile, film_id, slug, title, year, watched_date, rating, liked, source)
                        VALUES (?,?,?,?,?,?,?,?,?)
                        ON CONFLICT(profile, slug, ifnull(watched_date,''), ifnull(rating,-1))
                        DO NOTHING
                        """,
                        (
                            prof,
                            ev.film_id,
                            ev.slug,
                            ev.title,
                            ev.year,
                            ev.watched_date,
                            ev.rating,
                            int(ev.liked),
                            ev.source,
                        ),
                    )
                new += cur.rowcount
            self._conn.commit()
        return IngestCounts(total=total, new=new, updated=total - new)

    def watched_film_ids(self, profile: str = DEFAULT_PROFILE) -> set[int]:
        """Resolved film ids the profile has seen — the hard-negative mask."""
        prof = normalize_profile(profile)
        with self._lock:
            if prof == DEFAULT_PROFILE:
                rows = self._conn.execute(
                    "SELECT DISTINCT film_id FROM watch_event WHERE film_id IS NOT NULL"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT DISTINCT film_id FROM profile_watch "
                    "WHERE profile = ? AND film_id IS NOT NULL",
                    (prof,),
                ).fetchall()
        return {int(r["film_id"]) for r in rows}

    def replace_watchlist(
        self, items: Iterable[WatchlistItem], *, profile: str = DEFAULT_PROFILE
    ) -> int:
        """Replace the stored watchlist snapshot in one transaction; return row count."""
        prof = normalize_profile(profile)
        with self._lock:
            if prof == DEFAULT_PROFILE:
                rows = [
                    (it.slug, it.film_id, it.title, it.year, it.added_date, it.source)
                    for it in items
                ]
                self._conn.execute("DELETE FROM watchlist_item")
                if rows:
                    self._conn.executemany(
                        """
                        INSERT OR REPLACE INTO watchlist_item
                          (slug, film_id, title, year, added_date, source)
                        VALUES (?,?,?,?,?,?)
                        """,
                        rows,
                    )
            else:
                rows = [
                    (prof, it.slug, it.film_id, it.title, it.year, it.added_date, it.source)
                    for it in items
                ]
                self._conn.execute("DELETE FROM profile_watchlist WHERE profile = ?", (prof,))
                if rows:
                    self._conn.executemany(
                        """
                        INSERT OR REPLACE INTO profile_watchlist
                          (profile, slug, film_id, title, year, added_date, source)
                        VALUES (?,?,?,?,?,?,?)
                        """,
                        rows,
                    )
            self._conn.commit()
        return len(rows)

    def watchlist_film_ids(self, profile: str = DEFAULT_PROFILE) -> set[int]:
        """Resolved film ids currently on the profile's watchlist."""
        prof = normalize_profile(profile)
        with self._lock:
            if prof == DEFAULT_PROFILE:
                rows = self._conn.execute(
                    "SELECT DISTINCT film_id FROM watchlist_item WHERE film_id IS NOT NULL"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT DISTINCT film_id FROM profile_watchlist "
                    "WHERE profile = ? AND film_id IS NOT NULL",
                    (prof,),
                ).fetchall()
        return {int(r["film_id"]) for r in rows}

    def rebind_film_ids(self, artifact) -> tuple[int, int]:
        """Re-map stored watch events and watchlist items to `artifact`'s film_ids by slug.

        Keeps history intact when upgrading between indexes (e.g. data-v1 -> data-v2).
        Returns `(rebound_slugs, unresolved_slugs)`.
        """
        rebound = unresolved = 0
        with self._lock:
            changed = False
            for table in ("watch_event", "watchlist_item", "profile_watch", "profile_watchlist"):
                rows = self._conn.execute(f"SELECT DISTINCT slug, film_id FROM {table}").fetchall()
                updates: list[tuple[int | None, str]] = []
                for r in rows:
                    slug = r["slug"]
                    film = artifact.by_slug(slug)
                    target_id = film.film_id if film is not None else None
                    if table == "watch_event" and target_id is None:
                        unresolved += 1
                    if r["film_id"] != target_id:
                        updates.append((target_id, slug))
                        if table == "watch_event" and target_id is not None:
                            rebound += 1
                if updates:
                    self._conn.executemany(
                        f"UPDATE {table} SET film_id = ? WHERE slug = ?", updates
                    )
                    changed = True
            if changed:
                self._conn.commit()
        return rebound, unresolved

    def rated_history(self, profile: str = DEFAULT_PROFILE) -> list[dict]:
        """Every resolved watch with its rating and like flag, newest first.

        One row per film: a rewatch that added a rating must not give the film
        two votes in the S0 centroid, so the most recent rating wins.
        """
        prof = normalize_profile(profile)
        with self._lock:
            if prof == DEFAULT_PROFILE:
                rows = self._conn.execute(
                    """
                    SELECT film_id, rating, liked, watched_date
                    FROM watch_event w
                    WHERE film_id IS NOT NULL
                      AND rowid = (
                        SELECT rowid FROM watch_event
                        WHERE film_id = w.film_id AND film_id IS NOT NULL
                        ORDER BY watched_date IS NULL, watched_date DESC, rowid DESC
                        LIMIT 1
                      )
                    """
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT film_id, rating, liked, watched_date
                    FROM profile_watch w
                    WHERE profile = ? AND film_id IS NOT NULL
                      AND rowid = (
                        SELECT rowid FROM profile_watch
                        WHERE profile = ? AND film_id = w.film_id AND film_id IS NOT NULL
                        ORDER BY watched_date IS NULL, watched_date DESC, rowid DESC
                        LIMIT 1
                      )
                    """,
                    (prof, prof),
                ).fetchall()
        return [
            {
                "film_id": int(r["film_id"]),
                "rating": r["rating"],
                "liked": bool(r["liked"]),
                "watched_date": r["watched_date"],
            }
            for r in rows
        ]

    def recent_watches(self, limit: int = 5) -> list[dict]:
        """Most recently watched films that resolved to an artifact film id.

        Ordered by watch date (undated rows last, by insertion), which is what
        "my last N films" means; `watched_date` is ISO so string order is date
        order.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT film_id, slug, title, watched_date, rating
                FROM watch_event
                WHERE film_id IS NOT NULL
                ORDER BY watched_date IS NULL, watched_date DESC, rowid DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "film_id": int(r["film_id"]),
                "slug": r["slug"],
                "title": r["title"],
                "watched_date": r["watched_date"],
                "rating": r["rating"],
            }
            for r in rows
        ]

    def watch_history(self, limit: int = 50) -> list[dict]:
        """Recent watches with full detail, newest first.

        Unlike `recent_watches`, unresolved films are included: a film the user
        watched but the index never saw is still part of their history, and
        hiding it would make the history a lie. `film_id` is None for those.

        One row per film per watch (rewatches are separate events), ordered by
        watch date with undated rows last.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT film_id, slug, title, year, watched_date, rating, liked
                FROM watch_event
                ORDER BY watched_date IS NULL, watched_date DESC, rowid DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [
            {
                "film_id": r["film_id"],
                "slug": r["slug"],
                "title": r["title"],
                "year": r["year"],
                "watched_date": r["watched_date"],
                "rating": r["rating"],
                "liked": bool(r["liked"]),
            }
            for r in rows
        ]

    def add_to_history(self, film_id: int, slug: str, title: str) -> None:
        """Record a film as seen (drives `reject_seen_it` masking)."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO watch_event (film_id, slug, title, source)
                VALUES (?,?,?,'feedback')
                ON CONFLICT(slug, ifnull(watched_date,''), ifnull(rating,-1)) DO NOTHING
                """,
                (film_id, slug, title),
            )
            self._conn.commit()

    def append_feedback(self, fb: FeedbackEvent) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO rl_trajectory (film_id, feedback_type, query_id, reward, note)
                VALUES (?,?,?,?,?)
                """,
                (fb.film_id, fb.feedback_type, fb.query_id, fb.reward, fb.note),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def policy_vector(self) -> np.ndarray | None:
        """The learned user vector, or None before the first policy update."""
        with self._lock:
            row = self._conn.execute("SELECT vector FROM policy_state WHERE id=1").fetchone()
        if row is None:
            return None
        return np.frombuffer(row["vector"], dtype=np.float64)

    def policy_snapshot(self) -> tuple[np.ndarray, float, int, int] | None:
        """`(vector, exploration_temp, update_count, accept_count)` or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT vector, exploration_temp, update_count FROM policy_state WHERE id=1"
            ).fetchone()
            if row is None:
                return None
            accepts = self._conn.execute(
                "SELECT COUNT(*) FROM rl_trajectory WHERE feedback_type = 'accept'"
            ).fetchone()[0]
        return (
            np.frombuffer(row["vector"], dtype=np.float64),
            float(row["exploration_temp"]),
            int(row["update_count"]),
            int(accepts),
        )

    def set_policy_vector(self, vec: np.ndarray, temp: float, updates: int) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO policy_state (id, vector, exploration_temp, update_count, updated_at)
                VALUES (1, ?, ?, ?, datetime('now'))
                ON CONFLICT(id) DO UPDATE SET
                  vector=excluded.vector,
                  exploration_temp=excluded.exploration_temp,
                  update_count=excluded.update_count,
                  updated_at=excluded.updated_at
                """,
                (np.asarray(vec, dtype=np.float64).tobytes(), float(temp), int(updates)),
            )
            self._conn.commit()

    def record_unresolved(self, slug: str, title: str, year: int | None) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO unresolved_film (slug, title, year, last_seen)
                VALUES (?,?,?,datetime('now'))
                ON CONFLICT(slug) DO UPDATE SET
                  seen_count = unresolved_film.seen_count + 1,
                  last_seen = datetime('now')
                """,
                (slug, title, year),
            )
            self._conn.commit()

    def record_ingest_run(
        self, source: str, params: dict[str, object], counts: IngestCounts
    ) -> None:
        import json

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO ingest_run (source, params, started_at, finished_at, counts)
                VALUES (?,?,datetime('now'),datetime('now'),?)
                """,
                (source, json.dumps(params), json.dumps(counts.__dict__)),
            )
            self._conn.commit()

    def tmdb_cache_get(self, key: str, max_age_days: int = 90) -> str | None:
        """Cached TMDB payload, or None when missing or older than `max_age_days`."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT payload, cached_at FROM tmdb_cache
                WHERE key = ? AND cached_at >= datetime('now', ?)
                """,
                (key, f"-{int(max_age_days)} days"),
            ).fetchone()
        return row["payload"] if row else None

    def tmdb_cache_put(self, key: str, payload: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tmdb_cache (key, payload, cached_at)
                VALUES (?,?,datetime('now'))
                ON CONFLICT(key) DO UPDATE SET
                  payload=excluded.payload, cached_at=excluded.cached_at
                """,
                (key, payload),
            )
            self._conn.commit()


class _ProfileStateView:
    """Routes ingest calls to a named friend/partner profile without changing parsers."""

    def __init__(self, store: StateStore, profile: str) -> None:
        self._store = store
        self.profile = profile

    def upsert_watch_events(self, events: Iterable[WatchEvent]) -> IngestCounts:
        return self._store.upsert_watch_events(events, profile=self.profile)

    def replace_watchlist(self, items: Iterable[WatchlistItem]) -> int:
        return self._store.replace_watchlist(items, profile=self.profile)

    def record_unresolved(self, slug: str, title: str, year: int | None) -> None:
        self._store.record_unresolved(slug, title, year)

    def record_ingest_run(
        self, source: str, params: dict[str, object], counts: IngestCounts
    ) -> None:
        self._store.record_ingest_run(source, {**params, "profile": self.profile}, counts)
