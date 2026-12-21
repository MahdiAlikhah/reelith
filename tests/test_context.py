"""Startup wiring: optional providers must stay optional.

TMDB is only reachable when the user supplied a key; the live film-page bridge is
on by default and can be switched off.
"""

from __future__ import annotations

from reelith.context import build_context

TOY = "fixtures/toy"


def _ctx(tmp_dir, monkeypatch, **env):
    for key in ("TMDB_API_KEY", "REELITH_ENABLE_LIVE_FILM_PAGES"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return build_context(TOY, tmp_dir / "state.db")


def test_no_key_means_no_tmdb_client(tmp_dir, monkeypatch):
    ctx = _ctx(tmp_dir, monkeypatch)
    try:
        assert ctx.resolver._tmdb is None, "a run without TMDB_API_KEY must not build a client"
    finally:
        ctx.close()


def test_key_enables_the_tmdb_client(tmp_dir, monkeypatch):
    ctx = _ctx(tmp_dir, monkeypatch, TMDB_API_KEY="not-a-real-key")
    try:
        assert ctx.resolver._tmdb is not None
        assert ctx.resolver._tmdb.has_key
    finally:
        ctx.close()


def test_live_film_pages_are_on_by_default(tmp_dir, monkeypatch):
    ctx = _ctx(tmp_dir, monkeypatch)
    try:
        assert ctx.resolver._letterboxd is not None
    finally:
        ctx.close()


def test_live_film_pages_can_be_disabled(tmp_dir, monkeypatch):
    ctx = _ctx(tmp_dir, monkeypatch, REELITH_ENABLE_LIVE_FILM_PAGES="0")
    try:
        assert ctx.resolver._letterboxd is None
    finally:
        ctx.close()


def test_default_state_db_lives_under_reelith_home(tmp_dir, monkeypatch):
    monkeypatch.delenv("REELITH_STATE_DB", raising=False)
    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))
    ctx = build_context(TOY)
    try:
        assert (tmp_dir / "user_state.db").exists()
    finally:
        ctx.close()
