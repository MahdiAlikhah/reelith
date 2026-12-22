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
from reelith.ingest import archive as archive_mod
from reelith.ingest import rss as rss_mod
from reelith.ingest import scraper as scraper_mod
from reelith.oov import MissingAnchorError
from reelith.prompts import SYSTEM_PROMPT
from reelith.rl import FeedbackType, history_weights
from reelith.state import FeedbackEvent

DEFAULT_K = 10
REGION_SIZE = 50  # the sampler draws from the top-N by score
MAX_MISSING_REPORTED = 10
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


class MissingAnchor(TypedDict):
    title: str
    reason: str


class Attribution(TypedDict):
    title: str
    film_id: int | None
    similarity: float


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
    because: Attribution | None
    because_history: Attribution | None


class QueryResult(TypedDict):
    results: list[Recommendation]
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
    filter_coverage: dict[str, int]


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
                "rating_count": found.rating_count,
            },
            indent=2,
        )


def _register_prompts(server: MCPServer) -> None:
    """The two jobs a user starts rather than the model."""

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
        name="onboard",
        title="Load my Letterboxd history",
        description="Set up the personal side: a username or an export zip.",
    )
    def onboard() -> str:
        return (
            "Set up reelith for my Letterboxd account. Ask me for my username or "
            "the path to my export zip, then call ingest_letterboxd_data with "
            "exactly one of them."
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
    ) -> IngestResult:
        """Load the user's film history from a public Letterboxd profile or export zip.

        Pass exactly one of `username` (public profile) or `local_zip_path`
        (a `.zip` export). The zip is the fallback for private profiles.

        `truncated` is true when the profile pages could not be read and only the
        public RSS feed answered. That feed holds at most 100 entries, so the
        history is recent watches only — say so instead of implying it is complete.
        """
        if bool(username) == bool(local_zip_path):
            raise ToolError(
                "pass exactly one of username or local_zip_path "
                f"(got username={username!r}, local_zip_path={local_zip_path!r})"
            )
        ctx = _ctx()

        if local_zip_path:
            result = await asyncio.to_thread(
                archive_mod.ingest_from_zip,
                Path(local_zip_path),
                state=ctx.state,
                artifact=ctx.artifact,
            )
            truncated = False
        else:
            # Diary/ratings pages answer 403 to non-browser clients; RSS still
            # serves recent watches, so fall back to it instead of failing.
            try:
                result = await scraper_mod.ingest_from_username(
                    username,
                    state=ctx.state,
                    artifact=ctx.artifact,
                    max_pages=max_pages,
                )
                truncated = False
            except Exception:
                result = await rss_mod.ingest_from_rss(
                    username, state=ctx.state, artifact=ctx.artifact
                )
                truncated = True

        initialized = _initialize_policy(ctx, result)
        return {
            "source": result.source,
            "total_events": result.counts.total,
            "new_events": result.counts.new,
            "truncated": truncated,
            "unresolved": _unresolved_payload(ctx, result.unresolved),
            "policy_initialized": initialized,
        }

    @server.tool(
        structured_output=True,
        annotations=ToolAnnotations(
            readOnlyHint=True, destructiveHint=False, idempotentHint=False, openWorldHint=True
        ),
    )
    async def query_embedding_space(
        positive_anchor_movies: list[str],
        negative_anchor_movies: list[str] | None = None,
        k: int = DEFAULT_K,
        director: str | None = None,
        genre: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        runtime_max_minutes: int | None = None,
        include_watched: bool = False,
        seed: int | None = None,
    ) -> QueryResult:
        """Recommend films near the given anchors.

        Anchors are film titles you name yourself from the user's mood — never
        mood words. `missing_anchors` lists titles outside the local index.

        `director`, `genre`, and `runtime_max_minutes` need metadata the index
        may not carry; `filter_note` explains a filter that matched nothing.
        """
        ctx = _ctx()
        if not positive_anchor_movies:
            raise ToolError("positive_anchor_movies must contain at least one title")
        if k <= 0:
            raise ToolError(f"k must be positive, got {k}")
        if year_min is not None and year_max is not None and year_min > year_max:
            raise ToolError(f"year_min {year_min} is after year_max {year_max}")

        pos_rows, pos_vecs, missing, pos_anchors = await asyncio.to_thread(
            _resolve_titles, ctx, positive_anchor_movies
        )
        neg_rows, neg_vecs, missing_neg, _ = await asyncio.to_thread(
            _resolve_titles, ctx, negative_anchor_movies or []
        )
        missing.extend(missing_neg)

        if not pos_rows and not neg_rows and not pos_vecs and not neg_vecs:
            return {
                "results": [],
                "missing_anchors": missing[:MAX_MISSING_REPORTED],
                "region_size": 0,
                "mode": "none",
                "filter_note": "",
            }

        query = ctx.policy.build_query(
            pos_rows, neg_rows, ctx.engine, pos_vecs=pos_vecs, neg_vecs=neg_vecs
        )

        restrict = None
        filter_note = ""
        if any(
            v is not None for v in (director, genre, year_min, year_max, runtime_max_minutes)
        ):
            # A filter over a field the artifact does not carry would silently
            # return nothing, which reads as "no such films exist". Say so.
            filter_note = _filter_coverage_note(ctx, director, runtime_max_minutes, genre)
            if filter_note:
                return {
                    "results": [],
                    "missing_anchors": missing[:MAX_MISSING_REPORTED],
                    "region_size": 0,
                    "mode": "filtered",
                    "filter_note": filter_note,
                }
            restrict = ctx.artifact.rows_matching(
                director=director,
                genre=genre,
                year_min=year_min,
                year_max=year_max,
                runtime_max=runtime_max_minutes,
            ).tolist()
            if not restrict:
                return {
                    "results": [],
                    "missing_anchors": missing[:MAX_MISSING_REPORTED],
                    "region_size": 0,
                    "mode": "filtered",
                    "filter_note": "no film in the index matches those filters",
                }

        # Never recommend back the films the user just named.
        exclude = {*pos_rows, *neg_rows}
        if not include_watched:
            # State stores film ids; the engine works in row indices.
            watched = ctx.state.watched_film_ids()
            exclude.update(f.row for f in ctx.artifact.films if f.film_id in watched)

        pool = set(restrict) if restrict is not None else None
        available = (
            len(pool - exclude) if pool is not None else len(ctx.artifact.films) - len(exclude)
        )
        if not available:
            return {
                "results": [],
                "missing_anchors": missing[:MAX_MISSING_REPORTED],
                "region_size": 0,
                "mode": "filtered",
                "filter_note": "every matching film is an anchor or already watched",
            }

        result = await asyncio.to_thread(
            ctx.engine.query,
            list(query),
            k,
            sorted(exclude),
            restrict,
            REGION_SIZE,
            ctx.policy.temperature(),
            "score",
            "sample",
            seed if seed is not None else secrets.randbits(64),
        )

        anchor_pool = _pack_candidates(pos_anchors)
        history_pool = _pack_candidates(_liked_history_candidates(ctx))

        return {
            # The engine returns draw order (Hilbert sequence), which is what the
            # sampler means; a reader expects best-first, so sort for presentation.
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
                    "because": _best_match(ctx.artifact.matrix[row], anchor_pool),
                    "because_history": _best_match(ctx.artifact.matrix[row], history_pool),
                }
                for row, score in sorted(
                    zip(result.rows, result.scores, strict=True),
                    key=lambda pair: -pair[1],
                )
            ],
            "missing_anchors": missing[:MAX_MISSING_REPORTED],
            "region_size": min(max(REGION_SIZE, k), available),
            "mode": "sample",
            "filter_note": filter_note,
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
            "filter_coverage": {
                "year": sum(1 for f in films if f.year is not None),
                "runtime_minutes": sum(1 for f in films if f.runtime_minutes is not None),
                "director": sum(1 for f in films if f.director is not None),
                "genres": sum(1 for f in films if f.genres),
                "cast": sum(1 for f in films if f.cast),
                "imdb_id": sum(1 for f in films if f.imdb_id is not None),
                "total": len(films),
            },
        }


def _imdb_url(imdb_id: str | None) -> str | None:
    return f"https://www.imdb.com/title/{imdb_id}/" if imdb_id else None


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


def _liked_history_candidates(ctx: Context) -> list[tuple[str, int | None, np.ndarray]]:
    """Resolved 4★+ or liked films from the user's history for `because_history`."""
    out: list[tuple[str, int | None, np.ndarray]] = []
    for event in ctx.state.rated_history():
        if not event["liked"] and (event["rating"] is None or event["rating"] < 4.0):
            continue
        film = ctx.artifact.by_film_id(event["film_id"])
        if film is not None:
            out.append((film.title, film.film_id, ctx.artifact.matrix[film.row]))
    return out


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
