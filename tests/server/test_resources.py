"""Resources and prompts must answer over a real session, not just register.

Registered-but-unreadable is the failure mode worth testing: the engine state is
only useful if a client can enumerate and read it. Every handler here is async,
so the tests wrap calls in `asyncio.run`.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from reelith.context import build_context
from reelith.server import create_server, set_context

TOY = Path(__file__).resolve().parents[2] / "fixtures" / "toy"


@pytest.fixture
def srv(tmp_dir):
    """Uses the committed toy fixture: no network, no real index needed."""
    ctx = build_context(TOY, tmp_dir / "resources.db")
    server = create_server()
    set_context(ctx)
    try:
        yield server
    finally:
        set_context(None)
        ctx.close()


def run(coro):
    return asyncio.run(coro)


def read(server, uri: str) -> str:
    result = run(server.read_resource(uri))
    return result[0].content


def test_prompts_are_listed(srv):
    prompts = run(srv.list_prompts())
    assert {p.name for p in prompts} == {"recommend", "five_films", "onboard"}


def test_resource_templates_are_listed(srv):
    templates = run(srv.list_resource_templates())
    assert [t.uri_template for t in templates] == ["reelith://films/{slug}"]


def test_static_resources_are_listed(srv):
    resources = run(srv.list_resources())
    assert {str(r.uri) for r in resources} == {
        "reelith://index",
        "reelith://history",
        "reelith://taste",
    }


def test_index_resource_parses_as_json(srv):
    payload = json.loads(read(srv, "reelith://index"))
    # The toy fixture has its own keys, so only the computed field is guaranteed.
    assert "watched_in_history" in payload
    assert isinstance(payload["watched_in_history"], int)


def test_history_resource_is_a_json_list(srv):
    rows = json.loads(read(srv, "reelith://history"))
    assert isinstance(rows, list)
    if rows:
        assert {"film_id", "rating", "title"} <= set(rows[0])


def test_film_template_resolves(srv):
    payload = json.loads(read(srv, "reelith://films/toy-film-000"))
    assert payload["slug"] == "toy-film-000"
    assert payload["film_id"] > 0


def test_film_template_rejects_unknown_slug(srv):
    from mcp.server.mcpserver.exceptions import ResourceError

    with pytest.raises(ResourceError):
        read(srv, "reelith://films/definitely-not-a-film")


def test_prompt_renders_the_mood(srv):
    result = run(srv.get_prompt("recommend", {"mood": "cynical and slick"}))
    text = result.messages[0].content.text
    assert "cynical and slick" in text
    assert "query_embedding_space" in text


def test_onboard_prompt_names_the_tool(srv):
    result = run(srv.get_prompt("onboard", {}))
    text = result.messages[0].content.text
    assert "ingest_letterboxd_data" in text
    assert "query_embedding_space" in text


def test_five_films_prompt_and_taste_resource(srv):
    res = run(srv.get_prompt("five_films", {"films": "Stalker, Solaris, Cure"}))
    text = res.messages[0].content.text
    assert "Stalker, Solaris, Cure" in text and "query_embedding_space" in text
    taste = json.loads(read(srv, "reelith://taste"))
    assert taste["profile"] == "default" and taste["blind_spots"] == []
