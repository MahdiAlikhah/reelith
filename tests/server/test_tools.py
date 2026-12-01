"""Server tests: real MCP client sessions against the toy fixture. No network."""

from __future__ import annotations

import asyncio
import zipfile
from pathlib import Path

import pytest
from mcp import Client

from reelith.context import build_context
from reelith.server import create_server, set_context

TOY = "fixtures/toy"
DIARY = (
    "Date,Name,Year,Letterboxd URI\n"
    "2024-01-02,Toy Film 000,1950,https://letterboxd.com/film/toy-film-000/\n"
    "2024-02-02,Toy Film 001,1951,https://letterboxd.com/film/toy-film-001/\n"
)


def run(coro):
    return asyncio.run(coro)


def make_zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("diary.csv", DIARY.encode("utf-8-sig"))
    return path


class Session:
    """One server instance plus an in-process client (no pipes, no network)."""

    def __init__(self, tmp_dir: Path):
        self.tmp_dir = tmp_dir
        self.ctx = build_context(TOY, tmp_dir / "state.db")

    async def __aenter__(self) -> Client:
        set_context(self.ctx)
        self._client = Client(create_server())
        await self._client.__aenter__()
        return self._client

    async def __aexit__(self, *exc):
        await self._client.__aexit__(*exc)
        self.ctx.close()
        set_context(None)


@pytest.fixture
def client(tmp_dir):
    return Session(tmp_dir)


async def call(client: Client, name: str, **args) -> dict:
    result = await client.call_tool(name, args)
    return result.structured_content


async def call_error(client: Client, name: str, **args) -> str:
    """Call a tool expected to fail; return the error text the LLM would see."""
    result = await client.call_tool(name, args)
    assert result.is_error, f"{name} unexpectedly succeeded: {result.structured_content}"
    return result.content[0].text


def test_lists_exactly_three_tools(client):
    async def go():
        async with client as c:
            tools = await c.list_tools()
            return sorted(t.name for t in tools.tools)

    assert run(go()) == [
        "ingest_letterboxd_data",
        "query_embedding_space",
        "record_rl_feedback",
    ]


def test_ingest_zip(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "e.zip")
            return await call(c, "ingest_letterboxd_data", local_zip_path=str(z))

    out = run(go())
    assert out["source"] == "zip"
    assert out["new_events"] == 2
    assert out["policy_initialized"] is True


def test_ingest_rejects_both_args(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "b.zip")
            return await call_error(
                c, "ingest_letterboxd_data", username="x", local_zip_path=str(z)
            )

    assert "exactly one" in run(go())


def test_ingest_rejects_neither_arg(client):
    async def go():
        async with client as c:
            return await call_error(c, "ingest_letterboxd_data")

    assert "exactly one" in run(go())


def test_query_returns_distinct_results(client):
    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=5
            )

    out = run(go())
    assert out["mode"] == "sample"
    assert len(out["results"]) == 5
    assert len({r["film_id"] for r in out["results"]}) == 5


def test_query_result_shape(client):
    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3
            )

    out = run(go())
    for r in out["results"]:
        assert set(r) == {"film_id", "slug", "title", "year", "score"}
        assert -1.0 <= r["score"] <= 1.0


def test_query_results_are_best_first(client):
    """Presentation contract: a reader expects descending scores, not draw order."""

    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=10
            )

    scores = [r["score"] for r in run(go())["results"]]
    assert scores == sorted(scores, reverse=True)


def test_query_unknown_anchor_degrades_to_missing(client):
    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Zzz Not A Film"], k=3
            )

    out = run(go())
    assert out["results"] == []
    assert len(out["missing_anchors"]) == 1
    assert out["missing_anchors"][0]["title"] == "Zzz Not A Film"
    assert out["missing_anchors"][0]["reason"] in {
        "no_api_key",
        "no_tmdb_result",
        "no_proxy",
        "network",
    }


def test_query_rejects_empty_anchors(client):
    async def go():
        async with client as c:
            return await call_error(c, "query_embedding_space", positive_anchor_movies=[])

    assert "at least one" in run(go())


def test_query_rejects_bad_year_range(client):
    async def go():
        async with client as c:
            return await call_error(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                year_min=2000,
                year_max=1990,
            )

    assert "after year_max" in run(go())


def test_query_honors_metadata_filters(client):
    async def go():
        async with client as c:
            return await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                k=5,
                year_min=2000,
            )

    out = run(go())
    assert out["results"]
    assert all(r["year"] >= 2000 for r in out["results"])


def test_query_masks_watched_films(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "m.zip")
            await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=10
            )

    out = run(go())
    assert not ({"toy-film-000", "toy-film-001"} & {r["slug"] for r in out["results"]})


def test_query_include_watched(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "w.zip")
            await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            return await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                k=10,
                include_watched=True,
            )

    assert run(go())["results"]


def test_feedback_accept(client):
    async def go():
        async with client as c:
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3)
            return await call(
                c,
                "record_rl_feedback",
                movie_id=q["results"][0]["film_id"],
                feedback_type="accept",
            )

    out = run(go())
    assert out["policy_updated"] is True
    assert out["update_count"] >= 1
    assert 0.0 < out["exploration_temperature"] <= 0.15


def test_feedback_seen_it_leaves_vector_alone(client):
    async def go():
        async with client as c:
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3)
            return await call(
                c,
                "record_rl_feedback",
                movie_id=q["results"][0]["film_id"],
                feedback_type="reject_seen_it",
            )

    assert run(go())["policy_updated"] is False


def test_feedback_rejects_unknown_type(client):
    async def go():
        async with client as c:
            return await call_error(c, "record_rl_feedback", movie_id=1000, feedback_type="bogus")

    assert "unknown feedback_type" in run(go())


def test_feedback_rejects_unknown_movie(client):
    async def go():
        async with client as c:
            return await call_error(
                c, "record_rl_feedback", movie_id=999999, feedback_type="accept"
            )

    assert "not in the local index" in run(go())


def test_seen_it_stops_reappearing(client):
    async def go():
        async with client as c:
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3)
            fid = q["results"][0]["film_id"]
            await call(c, "record_rl_feedback", movie_id=fid, feedback_type="reject_seen_it")
            again = await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=10
            )
            return fid, again

    fid, again = run(go())
    assert fid not in {r["film_id"] for r in again["results"]}


def test_full_flow(client):
    """The spec's end-to-end path: ingest -> query -> feedback."""

    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "flow.zip")
            ing = await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 005"], k=5)
            fb = await call(
                c,
                "record_rl_feedback",
                movie_id=q["results"][0]["film_id"],
                feedback_type="accept",
                note="good call",
            )
            return ing, q, fb

    ing, q, fb = run(go())
    assert ing["new_events"] == 2
    assert len(q["results"]) == 5
    assert fb["policy_updated"] is True
