"""Wiring: build the server's object graph once at startup, failing loudly."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from reelith import _engine, bootstrap
from reelith.artifact import Artifact, ArtifactError
from reelith.ingest.letterboxd_live import LetterboxdClient
from reelith.oov import Resolver, TmdbClient
from reelith.rl import Policy
from reelith.state import StateStore

DEFAULT_STATE_DB = "user_state.db"


class StartupError(RuntimeError):
    """Actionable misconfiguration; the message is shown to the user verbatim."""


@dataclass
class Context:
    """Everything a tool call needs. One instance per process."""

    artifact: Artifact
    engine: _engine.Engine
    state: StateStore
    policy: Policy
    resolver: Resolver
    tmdb: TmdbClient | None = None

    def close(self) -> None:
        self.state.close()


def build_context(
    artifact_dir: str | Path | None = None,
    state_db: str | Path | None = None,
) -> Context:
    explicit = artifact_dir or os.environ.get("REELITH_ARTIFACT_DIR")
    if explicit:
        artifact_dir = Path(explicit)
    else:
        try:
            artifact_dir = bootstrap.build_if_missing()
        except RuntimeError as e:
            raise StartupError(str(e)) from e
        bootstrap.refresh_delta(artifact_dir)
    explicit_db = state_db or os.environ.get("REELITH_STATE_DB")
    state_db = Path(explicit_db) if explicit_db else bootstrap.home() / DEFAULT_STATE_DB

    try:
        artifact = Artifact(artifact_dir)
    except ArtifactError as e:
        raise StartupError(
            f"{e}\nBuild an artifact first, e.g.:\n"
            f"  python -m reelith.prep build --dataset <hf-dataset> --outdir {artifact_dir}\n"
            f"or use the committed test fixture: --artifact-dir fixtures/toy"
        ) from e

    try:
        engine = _engine.Engine(
            str(artifact.embeddings_path),
            artifact.rows,
            artifact.dim,
            [f.hilbert_rank for f in artifact.films],
        )
    except (ValueError, RuntimeError) as e:
        raise StartupError(f"cannot open the vector engine at {artifact_dir}: {e}") from e

    try:
        state = StateStore(state_db)
    except Exception as e:
        raise StartupError(f"cannot open the state database at {state_db}: {e}") from e

    state.rebind_film_ids(artifact)
    policy = Policy(artifact.dim, state)
    # TMDB is optional: only build a client when the user supplied a key, so a
    # run without one cannot reach api.themoviedb.org at all. The live film-page
    # bridge needs no key and stays on by default.
    tmdb = TmdbClient(state=state) if os.environ.get("TMDB_API_KEY") else None
    letterboxd = (
        LetterboxdClient()
        if os.environ.get("REELITH_ENABLE_LIVE_FILM_PAGES", "1").strip().lower()
        not in {"0", "false", "no"}
        else None
    )
    resolver = Resolver(artifact, engine, tmdb, letterboxd=letterboxd)
    return Context(
        artifact=artifact,
        engine=engine,
        state=state,
        policy=policy,
        resolver=resolver,
        tmdb=tmdb,
    )
