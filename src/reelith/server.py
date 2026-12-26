"""The only LLM-facing surface: five MCP tools over stdio.

The server never calls an LLM. The client (Claude Desktop et al.) routes language
to these tools and renders what comes back.
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ToolError
from mcp.types import ToolAnnotations

from reelith import __version__
from reelith.context import Context, StartupError, build_context
from reelith.foldin import fold_in_bundle, in_artifact
from reelith.ingest import exports as exports_mod
from reelith.ingest import rss as rss_mod
from reelith.ingest import scraper as scraper_mod
from reelith.oov import MissingAnchorError
from reelith.prompts import SYSTEM_PROMPT
from reelith.rl import (
    ALPHA_DEFAULT,
    NEGATIVE_WEIGHT,
    FeedbackType,
    compute_history_vector,
    history_weights,
    least_misery_score,
)
from reelith.state import DEFAULT_PROFILE, FeedbackEvent, normalize_profile

DEFAULT_K = 10
REGION_SIZE = 50  # the sampler draws from the top-N by score
MAX_MISSING_REPORTED = 10
LIVE_DISCOVER_BUDGET = 12
HEART = "\u2665"


# -- result schemas (LLM-facing contract; changes are ask-first) -----------
class UnresolvedFilm(TypedDict):
    slug: str
    title: str
    year: int | None


class IngestResult(TypedDict):
    source: str
    total_events: int
    new_events: int
    truncated: bool
    unresolved: list[UnresolvedFilm]
    policy_initialized: bool
    watchlist_count: int


class MissingAnchor(TypedDict):
    title: str
    reason: str


class Attribution(TypedDict):
    title: str
    film_id: int | None
    similarity: float


class ProfileFit(TypedDict):
    score: float
    because: Attribution | None


class WatchProviders(TypedDict):
    region: str
    flatrate: list[str]
    free: list[str]
    rent: list[str]
    buy: list[str]
    link: str | None


class Recommendation(TypedDict):
    film_id: int
    slug: str
    title: str
    year: int | None
    score: float
    director: str | None
    genres: list[str]
    runtime_minutes: int | None
    imdb_id: str | None
    imdb_url: str | None
    tmdb_id: int | None
    because: Attribution | None
    because_history: Attribution | None
    watch_providers: WatchProviders | None
    group_fit: dict[str, ProfileFit] | None


class LiveRecommendation(TypedDict):
    slug: str
    title: str
    year: int | None
    score: float
    director: str | None
    genres: list[str]
    runtime_minutes: int | None
    imdb_id: str | None
    imdb_url: str | None
    tmdb_id: int | None
    because: Attribution | None
    because_history: Attribution | None
    watch_providers: WatchProviders | None


class QueryResult(TypedDict):
    results: list[Recommendation]
    live_results: list[LiveRecommendation]
    missing_anchors: list[MissingAnchor]
    region_size: int
    mode: str
    filter_note: str


class FeedbackResult(TypedDict):
    policy_updated: bool
    exploration_temperature: float
    update_count: int


class HistoryEntry(TypedDict):
    film_id: int | None
    slug: str
    title: str
    year: int | None
    watched_date: str | None
    rating: float | None
    liked: bool


class HistoryResult(TypedDict):
    entries: list[HistoryEntry]
    total_watched: int
    in_index: int
    limit: int


class IndexInfo(TypedDict):
    films: int | None
    dim: int | None
    ratings: int | None
    source: str | None
    watched_in_history: int
    watchlist_count: int
    profiles: list[str]
    filter_coverage: dict[str, int]


class TasteBucket(TypedDict):
    name: str
    count: int
    average_rating: float | None


class BlindSpot(TypedDict):
    film_id: int
    slug: str
    title: str
    year: int | None
    director: str | None
    score: float
    imdb_url: str | None
    tmdb_id: int | None
    reason: str


class TasteProfile(TypedDict):
    profile: str
    total_watched: int
    rated_count: int
    liked_count: int
    average_rating: float | None
    watchlist_count: int
    top_genres: list[TasteBucket]
    top_decades: list[TasteBucket]
    top_directors: list[TasteBucket]
    blind_spots: list[BlindSpot]


_context: Context | None = None


def _ctx() -> Context:
    global _context
    if _context is None:
        _context = build_context()
    return _context


def set_context(ctx: Context | None) -> None:
    """Inject a prepared context (tests, or a caller that built one already)."""
    global _context
    _context = ctx


def create_server() -> MCPServer:
    server = MCPServer(
        name="reelith",
        version=__version__,
        instructions=SYSTEM_PROMPT,
        # The tool set is fixed for the process lifetime, so we never emit
        # list-changed notifications. Without this the server advertises
        # listChanged/subscribe=true, which is a capability it cannot honour.
        subscriptions=False,
    )
    _register(server)
    _register_resources(server)
    _register_prompts(server)
    return server


def _register_resources(server: MCPServer) -> None:
    """Read-only views of what the engine already holds.

    Resources let a human attach engine state to a conversation, which no tool
    can do: tool results are transient, resources are visible in the client's
    attachment picker and re-readable by the model.
    """

    @server.resource(
        "reelith://index",
        name="index",
        title="Index summary",
        description="Size, dimensions and provenance of the loaded vector index.",
        mime_type="application/json",
    )
    def index_summary() -> str:
        ctx = _ctx()
        meta = ctx.artifact.meta()
        return json.dumps(
            {
                "films": meta.get("films"),
                "dim": meta.get("dim"),
                "ratings": meta.get("ratings"),
                "users": meta.get("users"),
                "reduction": meta.get("reduction"),
                "source": meta.get("source"),
                "watched_in_history": len(ctx.state.watched_film_ids()),
            },
            indent=2,
        )

    @server.resource(
        "reelith://history",
        name="history",
        title="Watch history",
        description="Films are in your history with the rating that counts. Newest first.",
        mime_type="application/json",
    )
    def history() -> str:
        ctx = _ctx()
        rows = []
        for event in ctx.state.rated_history():
            film = ctx.artifact.by_film_id(event["film_id"])
            rows.append(
                {
                    "film_id": event["film_id"],
                    "slug": film.slug if film else None,
                    "title": film.title if film else None,
                    "year": film.year if film else None,
                    "rating": event["rating"],
                    "liked": event["liked"],
                    "watched_date": event["watched_date"],
                }
            )
        return json.dumps(rows, indent=2)

    @server.resource(
        "reelith://taste",
        name="taste",
        title="Taste profile and blind spots",
        description="Top genres, decades, directors, and unseen director blind spots.",
        mime_type="application/json",
    )
    def taste_resource() -> str:
        return json.dumps(_compute_taste_profile(_ctx(), DEFAULT_PROFILE, 5), indent=2)

    @server.resource(
        "reelith://films/{slug}",
        name="film",
        title="Film record",
        description="One film record as the index sees it (unpopulated fields are null/empty).",
        mime_type="application/json",
    )
    def film(slug: str) -> str:
        ctx = _ctx()
        found = ctx.artifact.by_slug(slug)
        if found is None:
            # ResourceError, not ValueError: the SDK reports a bare ValueError as
            # an internal error instead of a 404-style lookup failure.
            raise ResourceError(f"no film with slug {slug!r}")
        return json.dumps(
            {
                "film_id": found.film_id,
                "slug": found.slug,
                "title": found.title,
                "year": found.year,
                "runtime_minutes": found.runtime_minutes,
                "director": found.director,
                "genres": list(found.genres),
                "cast": list(found.cast),
                "imdb_id": found.imdb_id,
                "imdb_url": _imdb_url(found.imdb_id),
                "tmdb_id": found.tmdb_id,
                "rating_count": found.rating_count,
            },
            indent=2,
        )


def _register_prompts(server: MCPServer) -> None:
    """User-initiated entry points (with or without a watch-history account)."""

    @server.prompt(
        name="recommend",
        title="Recommend films",
        description="Start from a mood or a comparison; the assistant finds anchors.",
    )
    def recommend(mood: str) -> str:
        return (
            f"I want {mood}.\n\n"
            "Turn that into 1-3 anchor films, then call query_embedding_space and "
            "show me only what it returns."
        )

    @server.prompt(
        name="five_films",
        title="Start with 5 favorite films",
        description=(
            "No account needed: name 5 films you love to get grounded recommendations right away."
        ),
    )
    def five_films(films: str = "") -> str:
        if films.strip():
            return (
                f"Here are my favorite films: {films.strip()}.\n\n"
                "Pass them directly as positive_anchor_movies to query_embedding_space "
                "(no ingest needed) and show me only what the engine returns."
            )
        return (
            "Ask me to name 5 films I love (no Letterboxd/IMDb/Trakt account needed), "
            "then pass them directly as positive_anchor_movies to query_embedding_space "
            "and show me only what the engine returns."
        )

    @server.prompt(
        name="onboard",
        title="Load my film history",
        description=(
            "Start with 5 favorite films right away, or load a Letterboxd/IMDb/Trakt export."
        ),
    )
    def onboard() -> str:
        return (
            "Offer two ways to get started with reelith:\n"
            "1. No account needed: ask for 3-5 favorite films and call query_embedding_space "
            "directly.\n"
            "2. Full history + watched masking: ask for a Letterboxd username or the path to "
            "a local export file (Letterboxd .zip, IMDb .csv, or Trakt .zip/.json/.csv), then "
            "call ingest_letterboxd_data with exactly one of them."
        )


def _register(server: MCPServer) -> None:
    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True
        ),
    )
    async def ingest_letterboxd_data(
        username: str | None = None,
        local_zip_path: str | None = None,
        max_pages: int = 100,
        profile: str = DEFAULT_PROFILE,
    ) -> IngestResult:
        """Load film history from a Letterboxd profile or a local export file.

        Pass exactly one of `username` (public Letterboxd profile) or `local_zip_path`
        (a local Letterboxd `.zip`, IMDb `.csv` ratings/watchlist, or Trakt
        `.zip`/`.json`/`.csv` export — auto-detected).

        Pass `profile` (e.g. `"alex"`) to store a friend or partner's history
        separately for Watch-Together queries (`blend_with=["alex"]`) without
        touching your own `"default"` taste vector.

        `truncated` is true when the profile pages could not be read and only the
        public RSS feed answered. That feed holds at most 100 entries, so the
        history is recent watches only — say so instead of implying it is complete.
        """
        if bool(username) == bool(local_zip_path):
            raise ToolError(
                "pass exactly one of username or local_zip_path "
                f"(got username={username!r}, local_zip_path={local_zip_path!r})"
            )
        try:
            prof = normalize_profile(profile)
        except ValueError as e:
            raise ToolError(str(e)) from None

        ctx = _ctx()
        target_state = ctx.state.for_profile(prof)

        if local_zip_path:
            result = await asyncio.to_thread(
                exports_mod.ingest_from_path,
                Path(local_zip_path),
                state=target_state,
                artifact=ctx.artifact,
            )
            truncated = False
        else:
            # Diary/ratings pages answer 403 to non-browser clients; RSS still
            # serves recent watches, so fall back to it instead of failing.
            try:
                result = await scraper_mod.ingest_from_username(
                    username,
                    state=target_state,
                    artifact=ctx.artifact,
                    max_pages=max_pages,
                )
                truncated = False
            except Exception:
                result = await rss_mod.ingest_from_rss(
                    username, state=target_state, artifact=ctx.artifact
                )
                truncated = True

        initialized = _initialize_policy(ctx, result) if prof == DEFAULT_PROFILE else False
        return {
            "source": result.source,
            "total_events": result.counts.total,
            "new_events": result.counts.new,
            "truncated": truncated,
            "unresolved": _unresolved_payload(ctx, result.unresolved),
            "policy_initialized": initialized,
            "watchlist_count": len(ctx.state.watchlist_film_ids(prof)),
        }

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=False, openWorldHint=True
        ),
    )
    async def query_embedding_space(
        positive_anchor_movies: list[str] | None = None,
        negative_anchor_movies: list[str] | None = None,
        k: int = DEFAULT_K,
        director: str | None = None,
        genre: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        runtime_max_minutes: int | None = None,
        include_watched: bool = False,
        watchlist_only: bool = False,
        blend_with: list[str] | None = None,
        watch_region: str | None = None,
        streaming_provider: str | None = None,
        live_discover: bool = False,
        seed: int | None = None,
    ) -> QueryResult:
        """Recommend films near the given anchors.

        Anchors are film titles you name yourself from the user's mood — never
        mood words. `missing_anchors` lists titles outside the local index.

        Set `watchlist_only=True` to pick strictly from the user's ingested
        watchlist (anchors may be omitted to rank by taste `s_t`).

        Set `blend_with=["alex"]` (or multiple profiles loaded via
        `ingest_letterboxd_data(..., profile=...)`) for Watch-Together picks:
        excludes the union of everyone's watched films, scores candidates by
        least-misery overlap (`0.5*mean + 0.5*min`), and reports per-person
        `group_fit` (anchors optional).

        Optional live TMDB enrichments (require `TMDB_API_KEY`; no-op offline):
        - `watch_region` (e.g. `"US"`, `"GB"`): attach streaming/rent/buy availability.
        - `streaming_provider` (e.g. `"Netflix"`, `"MUBI"`): filter to subscription/free
          availability in `watch_region` (defaults to `"US"`).
        - `live_discover=True`: fold in and score brand-new/unindexed TMDB `/discover`
          releases in `live_results` (separate from indexed `results`).

        `director`, `genre`, and `runtime_max_minutes` need metadata the index
        may not carry; `filter_note` explains a filter that matched nothing.
        """
        ctx = _ctx()
        positives = positive_anchor_movies or []
        negatives = negative_anchor_movies or []
        blend_profiles = _resolve_blend_profiles(ctx, blend_with)
        if not positives and not watchlist_only and not blend_profiles:
            raise ToolError("positive_anchor_movies must contain at least one title")
        if k <= 0:
            raise ToolError(f"k must be positive, got {k}")
        if year_min is not None and year_max is not None and year_min > year_max:
            raise ToolError(f"year_min {year_min} is after year_max {year_max}")

        region = (
            watch_region.strip().upper()
            if watch_region and watch_region.strip()
            else ("US" if streaming_provider else None)
        )
        provider_needle = (
            streaming_provider.strip().casefold()
            if streaming_provider and streaming_provider.strip()
            else None
        )

        pos_rows, pos_vecs, missing, pos_anchors = await asyncio.to_thread(
            _resolve_titles, ctx, positives
        )
        neg_rows, neg_vecs, missing_neg, _ = await asyncio.to_thread(
            _resolve_titles, ctx, negatives
        )
        missing.extend(missing_neg)

        if (positives or negatives) and not (pos_rows or neg_rows or pos_vecs or neg_vecs):
            return {
                "results": [],
                "live_results": [],
                "missing_anchors": missing[:MAX_MISSING_REPORTED],
                "region_size": 0,
                "mode": "none",
                "filter_note": "",
            }

        taste_pairs: list[tuple[str, np.ndarray]] = []
        anchor_vec: np.ndarray | None = None
        if blend_profiles:
            taste_pairs = _blend_taste_vectors(ctx, blend_profiles)
            anchor_vec = _anchor_vector(ctx, pos_rows, neg_rows, pos_vecs, neg_vecs)
            if taste_pairs:
                group_centroid = np.mean([v for _, v in taste_pairs], axis=0)
                gnorm = float(np.linalg.norm(group_centroid))
                if gnorm > 0:
                    group_centroid = group_centroid / gnorm
                if anchor_vec is not None:
                    blended = ALPHA_DEFAULT * anchor_vec + (1.0 - ALPHA_DEFAULT) * group_centroid
                    bnorm = float(np.linalg.norm(blended))
                    query = (blended / bnorm if bnorm > 0 else blended).astype(np.float32).tolist()
                else:
                    query = group_centroid.astype(np.float32).tolist()
            else:
                query = ctx.policy.build_query(
                    pos_rows, neg_rows, ctx.engine, pos_vecs=pos_vecs, neg_vecs=neg_vecs
                )
        else:
            query = ctx.policy.build_query(
                pos_rows, neg_rows, ctx.engine, pos_vecs=pos_vecs, neg_vecs=neg_vecs
            )

        anchor_pool = _pack_candidates(pos_anchors)
        history_pool = _pack_candidates(_liked_history_candidates(ctx))

        notes: list[str] = []
        live_results: list[LiveRecommendation] = []
        if live_discover:
            if ctx.tmdb is None or not ctx.tmdb.has_key:
                notes.append("live_discover requires TMDB_API_KEY")
            else:
                live_results = await asyncio.to_thread(
                    _live_discover,
                    ctx,
                    query,
                    anchor_pool,
                    history_pool,
                    k=min(k, DEFAULT_K),
                    director=director,
                    genre=genre,
                    year_min=year_min,
                    year_max=year_max,
                    runtime_max_minutes=runtime_max_minutes,
                    region=region,
                    provider_needle=provider_needle,
                )

        if provider_needle and (ctx.tmdb is None or not ctx.tmdb.has_key):
            notes.append("streaming_provider filtering requires TMDB_API_KEY")
            return {
                "results": [],
                "live_results": live_results,
                "missing_anchors": missing[:MAX_MISSING_REPORTED],
                "region_size": 0,
                "mode": "filtered",
                "filter_note": "; ".join(notes),
            }
        if region and not provider_needle and (ctx.tmdb is None or not ctx.tmdb.has_key):
            notes.append("watch_providers requires TMDB_API_KEY")

        restrict = None
        if any(
            v is not None for v in (director, genre, year_min, year_max, runtime_max_minutes)
        ):
            # A filter over a field the artifact does not carry would silently
            # return nothing, which reads as "no such films exist". Say so.
            cov_note = _filter_coverage_note(ctx, director, runtime_max_minutes, genre)
            if cov_note:
                notes.append(cov_note)
                return {
                    "results": [],
                    "live_results": live_results,
                    "missing_anchors": missing[:MAX_MISSING_REPORTED],
                    "region_size": 0,
                    "mode": "filtered",
                    "filter_note": "; ".join(notes),
                }
            restrict = ctx.artifact.rows_matching(
                director=director,
                genre=genre,
                year_min=year_min,
                year_max=year_max,
                runtime_max=runtime_max_minutes,
            ).tolist()
            if not restrict:
                notes.append("no film in the index matches those filters")
                return {
                    "results": [],
                    "live_results": live_results,
                    "missing_anchors": missing[:MAX_MISSING_REPORTED],
                    "region_size": 0,
                    "mode": "filtered",
                    "filter_note": "; ".join(notes),
                }

        if watchlist_only:
            if blend_profiles:
                wl_ids, wl_note = _group_watchlist_ids(ctx, blend_profiles)
                if wl_note:
                    notes.append(wl_note)
            else:
                wl_ids = ctx.state.watchlist_film_ids()
            if not wl_ids:
                notes.append(
                    "no watchlist loaded; ingest a Letterboxd, IMDb, or Trakt export "
                    "(or public Letterboxd profile) with a watchlist first"
                )
                return {
                    "results": [],
                    "live_results": live_results,
                    "missing_anchors": missing[:MAX_MISSING_REPORTED],
                    "region_size": 0,
                    "mode": "filtered",
                    "filter_note": "; ".join(notes),
                }
            wl_rows = [f.row for f in ctx.artifact.films if f.film_id in wl_ids]
            restrict = (
                sorted(set(restrict) & set(wl_rows)) if restrict is not None else wl_rows
            )
            if not restrict:
                notes.append("no film in your watchlist matches those filters")
                return {
                    "results": [],
                    "live_results": live_results,
                    "missing_anchors": missing[:MAX_MISSING_REPORTED],
                    "region_size": 0,
                    "mode": "filtered",
                    "filter_note": "; ".join(notes),
                }

        # Never recommend back the films the user just named.
        exclude = {*pos_rows, *neg_rows}
        if not include_watched:
            # State stores film ids; the engine works in row indices.
            watched: set[int] = set()
            for prof in blend_profiles or [DEFAULT_PROFILE]:
                watched.update(ctx.state.watched_film_ids(prof))
            exclude.update(f.row for f in ctx.artifact.films if f.film_id in watched)

        pool = set(restrict) if restrict is not None else None
        available = (
            len(pool - exclude) if pool is not None else len(ctx.artifact.films) - len(exclude)
        )
        if not available:
            notes.append("every matching film is an anchor or already watched")
            return {
                "results": [],
                "live_results": live_results,
                "missing_anchors": missing[:MAX_MISSING_REPORTED],
                "region_size": 0,
                "mode": "filtered",
                "filter_note": "; ".join(notes),
            }

        if taste_pairs:
            min_pool = 100 if len(taste_pairs) >= 3 else REGION_SIZE
            fetch_k = min(max(min_pool, k * 5), available)
        elif provider_needle:
            fetch_k = min(max(k * 4, 25), available)
        else:
            fetch_k = k
        effective_region = max(REGION_SIZE, fetch_k)
        result = await asyncio.to_thread(
            ctx.engine.query,
            list(query),
            fetch_k,
            sorted(exclude),
            restrict,
            effective_region,
            ctx.policy.temperature(),
            "score",
            "sample",
            seed if seed is not None else secrets.randbits(64),
        )

        # The engine returns draw order (Hilbert sequence), which is what the
        # sampler means; a reader expects best-first, so sort for presentation.
        group_fit_by_row: dict[int, dict[str, ProfileFit]] = {}
        if taste_pairs and result.rows:
            cand_rows = list(result.rows)
            cand_vecs = ctx.artifact.matrix[cand_rows]
            combined, per_person = least_misery_score(
                cand_vecs, [v for _, v in taste_pairs], anchor_vec=anchor_vec
            )
            profile_pools = {
                p: _pack_candidates(_liked_history_candidates(ctx, p)) for p, _ in taste_pairs
            }
            order = np.argsort(-combined)
            ranked = [(cand_rows[int(i)], float(combined[int(i)])) for i in order]
            for i in order:
                idx = int(i)
                r = cand_rows[idx]
                vec = ctx.artifact.matrix[r]
                group_fit_by_row[r] = {
                    p: {
                        "score": round(float(per_person[idx, j]), 4),
                        "because": _best_match(vec, profile_pools[p]),
                    }
                    for j, (p, _) in enumerate(taste_pairs)
                }
        else:
            ranked = sorted(
                zip(result.rows, result.scores, strict=True),
                key=lambda pair: -pair[1],
            )

        providers_by_row: dict[int, WatchProviders | None] = {}
        if region and ctx.tmdb is not None and ctx.tmdb.has_key:
            ranked, providers_by_row = await asyncio.to_thread(
                _attach_providers,
                ctx,
                ranked,
                region,
                provider_needle,
                k,
            )
            if provider_needle and not ranked:
                notes.append(
                    f"no top recommendations are streaming on {streaming_provider} in {region}"
                )
        else:
            ranked = ranked[:k]

        return {
            "results": [
                {
                    "film_id": (f := ctx.artifact.films[row]).film_id,
                    "slug": f.slug,
                    "title": f.title,
                    "year": f.year,
                    "score": round(float(score), 4),
                    "director": f.director,
                    "genres": list(f.genres),
                    "runtime_minutes": f.runtime_minutes,
                    "imdb_id": f.imdb_id,
                    "imdb_url": _imdb_url(f.imdb_id),
                    "tmdb_id": f.tmdb_id,
                    "because": _best_match(ctx.artifact.matrix[row], anchor_pool),
                    "because_history": _best_match(ctx.artifact.matrix[row], history_pool),
                    "watch_providers": providers_by_row.get(row),
                    "group_fit": group_fit_by_row.get(row) if taste_pairs else None,
                }
                for row, score in ranked
            ],
            "live_results": live_results,
            "missing_anchors": missing[:MAX_MISSING_REPORTED],
            "region_size": min(effective_region, available),
            "mode": "blend" if taste_pairs else "sample",
            "filter_note": "; ".join(notes),
        }

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False
        ),
    )
    async def record_rl_feedback(
        movie_id: int,
        feedback_type: str,
        note: str | None = None,
    ) -> FeedbackResult:
        """Record what the user thought of a recommendation.

        feedback_type: "accept" (more like this), "reject_dislike" (not for me),
        or "reject_seen_it" (already seen — stops it being recommended again).
        """
        ctx = _ctx()
        try:
            fb = FeedbackType(feedback_type)
        except ValueError:
            valid = ", ".join(f.value for f in FeedbackType)
            raise ToolError(
                f"unknown feedback_type {feedback_type!r}; expected one of {valid}"
            ) from None

        film = ctx.artifact.by_film_id(movie_id)
        if film is None:
            raise ToolError(
                f"movie_id {movie_id} is not in the local index; "
                "use the film_id from query_embedding_space results"
            )

        ctx.state.append_feedback(
            FeedbackEvent(film_id=movie_id, feedback_type=fb.value, note=note)
        )

        if fb is FeedbackType.REJECT_SEEN_IT:
            ctx.state.add_to_history(movie_id, film.slug, film.title)
            info = ctx.policy.update(film.row, ctx.artifact.matrix[film.row], fb)
            policy_updated = False  # mask changed, vector deliberately unchanged
        else:
            info = ctx.policy.update(film.row, ctx.artifact.matrix[film.row], fb)
            policy_updated = True

        return {
            "policy_updated": policy_updated,
            "exploration_temperature": round(info.temperature, 4),
            "update_count": info.update_count,
        }

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
    )
    async def get_watch_history(limit: int = 20) -> HistoryResult:
        """Read the user's watch history: what they watched, when, and their rating.

        Newest first. `limit` caps how many entries come back (default 20).

        Films the local index does not know are still listed, with `film_id`
        null: they were watched, they just cannot anchor a recommendation.
        """
        ctx = _ctx()
        if limit <= 0:
            raise ToolError(f"limit must be positive, got {limit}")
        entries = ctx.state.watch_history(limit)
        total = len(ctx.state.watched_film_ids())
        return {
            "entries": entries,
            "total_watched": total,
            "in_index": sum(1 for e in entries if e["film_id"] is not None),
            "limit": limit,
        }

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
    )
    async def get_index_info() -> IndexInfo:
        """Describe the loaded vector index and how far the metadata filters reach.

        Use this before promising a filter: `filter_coverage` counts how many
        films actually carry each field, so a filter over an empty field is
        visible before it silently returns nothing.
        """
        ctx = _ctx()
        meta = ctx.artifact.meta()
        films = ctx.artifact.films
        return {
            "films": len(films),
            "dim": ctx.artifact.dim,
            "ratings": meta.get("ratings"),
            "source": meta.get("source") or meta.get("dataset"),
            "watched_in_history": len(ctx.state.watched_film_ids()),
            "watchlist_count": len(ctx.state.watchlist_film_ids()),
            "profiles": ctx.state.list_profiles(),
            "filter_coverage": {
                "year": sum(1 for f in films if f.year is not None),
                "runtime_minutes": sum(1 for f in films if f.runtime_minutes is not None),
                "director": sum(1 for f in films if f.director is not None),
                "genres": sum(1 for f in films if f.genres),
                "cast": sum(1 for f in films if f.cast),
                "imdb_id": sum(1 for f in films if f.imdb_id is not None),
                "tmdb_id": sum(1 for f in films if f.tmdb_id is not None),
                "total": len(films),
            },
        }

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
        ),
    )
    async def get_taste_profile(
        profile: str = DEFAULT_PROFILE,
        top_n: int = 5,
    ) -> TasteProfile:
        """Summarize a profile's top genres, decades, directors, and unseen blind spots.

        Computed locally from stored watch history and index metadata (zero network).
        `blind_spots` lists unseen films by the profile's favorite directors, ranked by
        fit to their taste vector.
        """
        if top_n <= 0:
            raise ToolError(f"top_n must be positive, got {top_n}")
        try:
            prof = normalize_profile(profile)
        except ValueError as e:
            raise ToolError(str(e)) from None
        ctx = _ctx()
        if prof != DEFAULT_PROFILE and prof not in set(ctx.state.list_profiles()):
            raise ToolError(
                f"unknown profile {prof!r}; ingest it first with "
                f"ingest_letterboxd_data(..., profile={prof!r})"
            )
        return await asyncio.to_thread(_compute_taste_profile, ctx, prof, top_n)


def _imdb_url(imdb_id: str | None) -> str | None:
    return f"https://www.imdb.com/title/{imdb_id}/" if imdb_id else None


def _provider_matches(providers: dict | None, needle: str) -> bool:
    if not providers:
        return False
    names = [*(providers.get("flatrate") or ()), *(providers.get("free") or ())]
    return any(needle in name.casefold() for name in names)


def _safe_providers(tmdb, tmdb_id: int | None, region: str) -> WatchProviders | None:
    if tmdb is None or tmdb_id is None:
        return None
    try:
        return tmdb.watch_providers(tmdb_id, region)
    except Exception:
        return None


def _attach_providers(
    ctx: Context,
    ranked: list[tuple[int, float]],
    region: str,
    provider_needle: str | None,
    limit: int,
) -> tuple[list[tuple[int, float]], dict[int, WatchProviders | None]]:
    kept: list[tuple[int, float]] = []
    providers_by_row: dict[int, WatchProviders | None] = {}
    for row, score in ranked:
        film = ctx.artifact.films[row]
        wp = _safe_providers(ctx.tmdb, film.tmdb_id, region)
        if provider_needle is not None and not _provider_matches(wp, provider_needle):
            continue
        providers_by_row[row] = wp
        kept.append((row, score))
        if len(kept) >= limit:
            break
    return kept, providers_by_row


def _live_discover(
    ctx: Context,
    query: np.ndarray,
    anchor_pool,
    history_pool,
    *,
    k: int,
    director: str | None,
    genre: str | None,
    year_min: int | None,
    year_max: int | None,
    runtime_max_minutes: int | None,
    region: str | None,
    provider_needle: str | None,
) -> list[LiveRecommendation]:
    """Fold in unindexed TMDB `/discover` hits on the fly and rank against `query`."""
    if ctx.tmdb is None or not ctx.tmdb.has_key:
        return []
    q = np.asarray(query, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm > 0:
        q = q / q_norm

    try:
        candidates = ctx.tmdb.discover_movies(
            release_date_gte=f"{year_min}-01-01" if year_min is not None else None,
            release_date_lte=f"{year_max}-12-31" if year_max is not None else None,
            genre=genre,
            watch_region=region,
            min_votes=25,
            page=1,
        )
    except Exception:
        return []

    dir_needle = director.casefold() if director else None
    scored: list[LiveRecommendation] = []
    checked = 0
    for item in candidates:
        if checked >= LIVE_DISCOVER_BUDGET:
            break
        tid = item.get("id")
        if tid is None:
            continue
        title = str(item.get("title") or "").strip()
        rel = str(item.get("release_date") or "")
        yr = int(rel[:4]) if len(rel) >= 4 and rel[:4].isdigit() else None
        if in_artifact(ctx.artifact, tmdb_id=int(tid), title=title, year=yr):
            continue
        checked += 1
        try:
            bundle = ctx.tmdb.movie_bundle(int(tid))
        except Exception:
            continue
        if not bundle:
            continue
        folded = fold_in_bundle(bundle, ctx.artifact)
        if folded is None:
            continue
        film, vec = folded
        if dir_needle and (not film["director"] or dir_needle not in film["director"].casefold()):
            continue
        if runtime_max_minutes is not None and (
            film["runtime_minutes"] is None or film["runtime_minutes"] > runtime_max_minutes
        ):
            continue
        wp = _safe_providers(ctx.tmdb, film["tmdb_id"], region) if region else None
        if provider_needle is not None and not _provider_matches(wp, provider_needle):
            continue
        scored.append(
            {
                "slug": film["slug"],
                "title": film["title"],
                "year": film["year"],
                "score": round(float(vec @ q), 4),
                "director": film["director"],
                "genres": list(film["genres"]),
                "runtime_minutes": film["runtime_minutes"],
                "imdb_id": film["imdb_id"],
                "imdb_url": _imdb_url(film["imdb_id"]),
                "tmdb_id": film["tmdb_id"],
                "because": _best_match(vec, anchor_pool),
                "because_history": _best_match(vec, history_pool),
                "watch_providers": wp,
            }
        )
    scored.sort(key=lambda r: -r["score"])
    return scored[:k]


def _filter_coverage_note(
    ctx: Context,
    director: str | None,
    runtime_max_minutes: int | None,
    genre: str | None = None,
) -> str:
    """Explain a filter that the artifact cannot support, or "".

    An older index (data-v1) carries `year` for a minority of films and no
    `director`/`runtime_minutes`/`genres` at all, so filtering on those fields
    yields zero rows for a reason that has nothing to do with the user's taste.
    """
    films = ctx.artifact.films
    unsupported = []
    if director is not None and not any(f.director for f in films):
        unsupported.append("director")
    if genre is not None and not any(getattr(f, "genres", None) for f in films):
        unsupported.append("genre")
    if runtime_max_minutes is not None and not any(f.runtime_minutes for f in films):
        unsupported.append("runtime_minutes")
    if not unsupported:
        return ""
    return (
        f"this index carries no {' or '.join(unsupported)} data, so that filter "
        "matches nothing; drop it and filter by year instead"
    )


def _resolve_titles(ctx: Context, titles: list[str]):
    """Titles -> (rows, synthetic vectors, structured misses, attribution candidates).

    Imputed anchors have no row in the mmap, so they travel as vectors and are
    folded into the query by `Policy.build_query`.

    A trailing year in the title ("Union County (2026)") is honoured: Letterboxd
    uses the same bare slug for several films, so dropping it silently anchors
    on a different year's film.
    """
    rows: list[int] = []
    vecs: list[list[float]] = []
    missing: list[dict] = []
    anchors: list[tuple[str, int | None, np.ndarray]] = []
    for title in titles:
        name, year = split_title_year(title)
        try:
            anchor = ctx.resolver.resolve(name, year)
        except MissingAnchorError as e:
            missing.append({"title": title, "reason": e.reason})
            continue
        if anchor.row is not None:
            rows.append(anchor.row)
            film = ctx.artifact.films[anchor.row]
            anchors.append((film.title, film.film_id, ctx.artifact.matrix[anchor.row]))
        elif anchor.synthetic is not None:
            syn = list(anchor.synthetic)
            vecs.append(syn)
            v = np.asarray(syn, dtype=np.float32)
            norm = float(np.linalg.norm(v))
            anchors.append((anchor.title, None, v / norm if norm > 0 else v))
    return rows, vecs, missing, anchors


def _liked_history_candidates(
    ctx: Context, profile: str = DEFAULT_PROFILE
) -> list[tuple[str, int | None, np.ndarray]]:
    """Resolved 4★+ or liked films from `profile`'s history for attribution."""
    out: list[tuple[str, int | None, np.ndarray]] = []
    for event in ctx.state.rated_history(profile):
        if not event["liked"] and (event["rating"] is None or event["rating"] < 4.0):
            continue
        film = ctx.artifact.by_film_id(event["film_id"])
        if film is not None:
            out.append((film.title, film.film_id, ctx.artifact.matrix[film.row]))
    return out


def _resolve_blend_profiles(ctx: Context, blend_with: list[str] | None) -> list[str]:
    """Validate `blend_with` and include `'default'` when the primary user has state."""
    if not blend_with:
        return []
    known = set(ctx.state.list_profiles())
    requested: list[str] = []
    for raw in blend_with:
        try:
            name = normalize_profile(raw)
        except ValueError as e:
            raise ToolError(str(e)) from None
        if name != DEFAULT_PROFILE and name not in known:
            raise ToolError(
                f"unknown profile {name!r}; ingest it first with "
                f"ingest_letterboxd_data(..., profile={name!r})"
            )
        if name not in requested:
            requested.append(name)

    has_default = bool(
        ctx.state.watched_film_ids()
        or ctx.state.watchlist_film_ids()
        or ctx.policy.update_count > 0
    )
    if has_default and DEFAULT_PROFILE not in requested:
        return [DEFAULT_PROFILE, *requested]
    return requested


def _blend_taste_vectors(ctx: Context, profiles: list[str]) -> list[tuple[str, np.ndarray]]:
    """Return `(profile_name, unit_taste_vec)` for every participant with history/policy."""
    out: list[tuple[str, np.ndarray]] = []
    for prof in profiles:
        if prof == DEFAULT_PROFILE:
            if ctx.state.watched_film_ids() or ctx.policy.update_count > 0:
                out.append((prof, ctx.policy.vector))
            continue
        rows, ratings, liked = [], [], []
        for event in ctx.state.rated_history(prof):
            film = ctx.artifact.by_film_id(event["film_id"])
            if film is None:
                continue
            rows.append(film.row)
            ratings.append(event["rating"])
            liked.append(event["liked"])
        if rows:
            out.append(
                (prof, compute_history_vector(rows, ctx.engine, history_weights(ratings, liked)))
            )
    return out


def _anchor_vector(
    ctx: Context,
    pos_rows: list[int],
    neg_rows: list[int],
    pos_vecs: list[list[float]],
    neg_vecs: list[list[float]],
) -> np.ndarray | None:
    pos_parts = [np.asarray(v, dtype=np.float64) for v in pos_vecs]
    neg_parts = [np.asarray(v, dtype=np.float64) for v in neg_vecs]
    if pos_rows:
        pos_parts.append(np.asarray(ctx.engine.centroid(pos_rows, None), dtype=np.float64))
    if neg_rows:
        neg_parts.append(np.asarray(ctx.engine.centroid(neg_rows, None), dtype=np.float64))
    if not pos_parts and not neg_parts:
        return None
    merged = np.sum([*pos_parts, *(-NEGATIVE_WEIGHT * v for v in neg_parts)], axis=0)
    norm = float(np.linalg.norm(merged))
    return merged / norm if norm > 0 else None


def _group_watchlist_ids(ctx: Context, profiles: list[str]) -> tuple[set[int], str]:
    """Prefer films on >=2 participants' watchlists; fall back to the union."""
    counts: dict[int, int] = {}
    for prof in profiles:
        for fid in ctx.state.watchlist_film_ids(prof):
            counts[fid] = counts.get(fid, 0) + 1
    if not counts:
        return set(), ""
    shared = {fid for fid, n in counts.items() if n >= 2}
    if shared:
        return shared, f"shared watchlist picks ({len(shared)} in common)"
    return set(counts), ""


def _split_directors(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _rank_buckets(
    buckets: dict[str, list[float]], top_n: int
) -> list[TasteBucket]:
    # buckets[name] = [count, rating_sum, rating_n, high_signal_count]
    ordered = sorted(
        buckets.items(),
        key=lambda kv: (
            -kv[1][3],
            -kv[1][0],
            -(kv[1][1] / kv[1][2] if kv[1][2] else 0.0),
            kv[0],
        ),
    )
    return [
        {
            "name": name,
            "count": int(stats[0]),
            "average_rating": round(stats[1] / stats[2], 2) if stats[2] else None,
        }
        for name, stats in ordered[:top_n]
    ]


def _compute_taste_profile(ctx: Context, profile: str, top_n: int) -> TasteProfile:
    events = ctx.state.rated_history(profile)
    watched_ids = ctx.state.watched_film_ids(profile)
    watchlist_count = len(ctx.state.watchlist_film_ids(profile))
    if not events:
        return {
            "profile": profile,
            "total_watched": 0,
            "rated_count": 0,
            "liked_count": 0,
            "average_rating": None,
            "watchlist_count": watchlist_count,
            "top_genres": [],
            "top_decades": [],
            "top_directors": [],
            "blind_spots": [],
        }

    genre_b: dict[str, list[float]] = {}
    decade_b: dict[str, list[float]] = {}
    dir_b: dict[str, list[float]] = {}
    ratings_all: list[float] = []
    liked_count = 0

    def _add(store: dict[str, list[float]], key: str, rating: float | None, is_high: bool) -> None:
        rec = store.setdefault(key, [0.0, 0.0, 0.0, 0.0])
        rec[0] += 1.0
        if rating is not None:
            rec[1] += float(rating)
            rec[2] += 1.0
        if is_high:
            rec[3] += 1.0

    for ev in events:
        film = ctx.artifact.by_film_id(ev["film_id"])
        if film is None:
            continue
        rating = ev["rating"]
        liked = bool(ev["liked"])
        if rating is not None:
            ratings_all.append(float(rating))
        if liked:
            liked_count += 1
        is_high = liked or (rating is not None and rating >= 4.0)
        for g in film.genres:
            _add(genre_b, g, rating, is_high)
        if film.year is not None:
            _add(decade_b, f"{(film.year // 10) * 10}s", rating, is_high)
        for d in _split_directors(film.director):
            _add(dir_b, d, rating, is_high)

    top_genres = _rank_buckets(genre_b, top_n)
    top_decades = _rank_buckets(decade_b, top_n)
    top_directors = _rank_buckets(dir_b, top_n)

    # Director blind spots: unseen films by favorite directors ranked by taste fit.
    loved_dirs = [b for b in _rank_buckets(dir_b, max(top_n * 2, 10)) if dir_b[b["name"]][3] > 0]
    if not loved_dirs:
        loved_dirs = top_directors
    loved_map = {b["name"].casefold(): b for b in loved_dirs}

    taste_pairs = _blend_taste_vectors(ctx, [profile])
    taste_vec = taste_pairs[0][1] if taste_pairs else None

    blind_spots: list[BlindSpot] = []
    if loved_map and taste_vec is not None:
        raw_cands: list[tuple[float, int, object, TasteBucket]] = []
        for f in ctx.artifact.films:
            if f.film_id in watched_ids or not f.director:
                continue
            matched = next(
                (
                    loved_map[d.casefold()]
                    for d in _split_directors(f.director)
                    if d.casefold() in loved_map
                ),
                None,
            )
            if matched is None:
                continue
            score = float(ctx.artifact.matrix[f.row] @ taste_vec)
            rc = f.rating_count if f.rating_count is not None else 100
            raw_cands.append((score, rc, f, matched))

        # Prefer well-rated films (>=50 ratings) when available so obscure shorts don't dominate.
        confident = [c for c in raw_cands if c[1] >= 50]
        pool = confident if len(confident) >= top_n else raw_cands
        pool.sort(key=lambda item: (-item[0], -item[1]))

        per_dir: dict[str, int] = {}
        for score, _, f, bucket in pool:
            dname = bucket["name"]
            if per_dir.get(dname, 0) >= 2:
                continue
            per_dir[dname] = per_dir.get(dname, 0) + 1
            detail = f"{bucket['count']} watched"
            if bucket["average_rating"] is not None:
                detail += f", avg {bucket['average_rating']:.1f}★"
            blind_spots.append(
                {
                    "film_id": f.film_id,
                    "slug": f.slug,
                    "title": f.title,
                    "year": f.year,
                    "director": f.director,
                    "score": round(score, 4),
                    "imdb_url": _imdb_url(f.imdb_id),
                    "tmdb_id": f.tmdb_id,
                    "reason": f"Unseen film by {dname} ({detail})",
                }
            )
            if len(blind_spots) >= top_n:
                break

    return {
        "profile": profile,
        "total_watched": len(watched_ids),
        "rated_count": len(ratings_all),
        "liked_count": liked_count,
        "average_rating": round(sum(ratings_all) / len(ratings_all), 2) if ratings_all else None,
        "watchlist_count": watchlist_count,
        "top_genres": top_genres,
        "top_decades": top_decades,
        "top_directors": top_directors,
        "blind_spots": blind_spots,
    }


def _pack_candidates(
    items: list[tuple[str, int | None, np.ndarray]],
) -> tuple[list[str], list[int | None], np.ndarray | None]:
    if not items:
        return [], [], None
    titles = [t for t, _, _ in items]
    ids = [fid for _, fid, _ in items]
    mat = np.asarray([v for _, _, v in items], dtype=np.float32)
    return titles, ids, mat


def _best_match(
    vec: np.ndarray,
    pool: tuple[list[str], list[int | None], np.ndarray | None],
) -> Attribution | None:
    titles, ids, mat = pool
    if mat is None:
        return None
    sims = mat @ vec
    i = int(np.argmax(sims))
    return {"title": titles[i], "film_id": ids[i], "similarity": round(float(sims[i]), 4)}


TITLE_YEAR_RE = re.compile(r"^(?P<title>.+?)\s*\((?P<year>(?:18|19|20)\d{2})\)\s*$")


def split_title_year(text: str) -> tuple[str, int | None]:
    """`"Union County (2026)"` -> `("Union County", 2026)`; otherwise year None."""
    m = TITLE_YEAR_RE.match(text or "")
    if m:
        return m.group("title"), int(m.group("year"))
    return (text or "").strip(), None


def _unresolved_payload(ctx: Context, slugs: list[str]) -> list[dict]:
    """Report unresolved slugs with whatever metadata the ingest captured."""
    out = []
    for slug in slugs[:MAX_MISSING_REPORTED]:
        film = ctx.artifact.by_slug(slug)
        out.append(
            {
                "slug": slug,
                "title": film.title if film else slug.replace("-", " ").title(),
                "year": film.year if film else None,
            }
        )
    return out


def _initialize_policy(ctx: Context, result) -> bool:
    """Initialize S0 from the freshly loaded history, unless RL feedback already moved s_t."""
    if ctx.policy.update_count > 0:
        return False
    rows = []
    ratings = []
    liked = []
    for event in ctx.state.rated_history():
        film = ctx.artifact.by_film_id(event["film_id"])
        if film is None:
            continue
        rows.append(film.row)
        ratings.append(event["rating"])
        liked.append(event["liked"])
    if not rows:
        return False
    ctx.policy.initialize_from_history(rows, ctx.engine, history_weights(ratings, liked))
    return True


def main() -> None:
    # `reelith doctor` diagnoses the install; everything else is an MCP server.
    if len(sys.argv) > 1 and sys.argv[1] == "doctor":
        from reelith.doctor import main as doctor_main

        doctor_main()
        return
    try:
        ctx = build_context()
    except StartupError as e:
        raise SystemExit(f"reelith: {e}") from e
    set_context(ctx)
    try:
        # A human in a terminal would otherwise see the index download and then
        # wait forever: stdio serving blocks on stdin, which no one is writing.
        # sys.stdin is None under pythonw, so it cannot be assumed to exist.
        if sys.stdin is not None and sys.stdin.isatty():
            print(
                "reelith is an MCP server, not a command-line tool: it talks JSON-RPC\n"
                "over stdin/stdout and waits to be driven by a client.\n"
                "\n"
                "Add it to your MCP client:\n"
                '  { "mcpServers": { "reelith": { "command": "uvx", '
                '"args": ["reelith"] } } }\n'
                "\n"
                "Run `reelith doctor` to check the install.",
                file=sys.stderr,
            )
            return
        create_server().run("stdio")
    finally:
        ctx.close()
