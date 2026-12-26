"""The wire contract a real MCP client depends on.

Covers what the 2026-07-28 spec makes mandatory and what silently breaks stdio
servers: a clean stdout channel, declared capabilities we can actually honour,
deterministic tool ordering, outputSchema conformance, and errors arriving as
isError results rather than protocol faults.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "fixtures" / "toy"

META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientInfo": {"name": "pytest", "version": "0"},
    "io.modelcontextprotocol/clientCapabilities": {},
}


class Session:
    """Minimal stateless (2026-07-28) JSON-RPC client over the real process."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self.proc = proc
        self._id = 0

    def request(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._id,
            "method": method,
            "params": {"_meta": META, **(params or {})},
        }
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        # A stray print() upstream shows up here as non-JSON.
        return json.loads(line)


@pytest.fixture
def session(tmp_dir, reelith_exe):
    env = {
        k: v for k, v in os.environ.items() if k not in ("REELITH_ARTIFACT_DIR", "REELITH_STATE_DB")
    }
    env["REELITH_ARTIFACT_DIR"] = str(ARTIFACT)
    env["REELITH_STATE_DB"] = str(tmp_dir / "wire.db")
    proc = subprocess.Popen(
        [str(reelith_exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        bufsize=1,
        env=env,
    )
    try:
        yield Session(proc)
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_discover_returns_version_capabilities_and_instructions(session):
    result = session.request("server/discover")["result"]
    assert result["resultType"] == "complete"
    assert result["cacheScope"] in ("public", "private")
    assert "ttlMs" in result
    assert result["capabilities"]["tools"] is not None
    # The router rules are the server's only way to teach a client how to use it.
    assert "anchor" in result["instructions"].lower()


def test_capabilities_do_not_promise_notifications_we_never_send(session):
    caps = session.request("server/discover")["result"]["capabilities"]
    # The tool set is fixed for the process lifetime; advertising listChanged
    # or subscribe would be a capability the server cannot honour.
    assert caps["tools"]["listChanged"] is False
    assert caps["resources"]["subscribe"] is False
    assert caps["prompts"]["listChanged"] is False


def test_tools_list_is_deterministic_and_complete(session):
    first = [t["name"] for t in session.request("tools/list")["result"]["tools"]]
    second = [t["name"] for t in session.request("tools/list")["result"]["tools"]]
    assert first == second, "tools/list order must not vary between calls"
    assert first == [
        "ingest_letterboxd_data",
        "query_embedding_space",
        "record_rl_feedback",
        "get_watch_history",
        "get_index_info",
        "get_taste_profile",
    ]


def test_every_tool_declares_input_and_output_schema(session):
    for tool in session.request("tools/list")["result"]["tools"]:
        assert tool["inputSchema"]["type"] == "object"
        assert "outputSchema" in tool, f"{tool['name']} declares no outputSchema"
        assert tool["outputSchema"]["type"] == "object"


def test_successful_call_returns_conforming_structured_content(session):
    result = session.request(
        "tools/call",
        {
            "name": "query_embedding_space",
            "arguments": {"positive_anchor_movies": ["Toy Film 000"], "k": 3},
        },
    )["result"]
    assert result["resultType"] == "complete"
    structured = result["structuredContent"]
    assert set(structured) == {
        "results",
        "live_results",
        "missing_anchors",
        "region_size",
        "mode",
        "filter_note",
    }
    assert len(structured["results"]) == 3
    # The text block must still carry the JSON, for clients that ignore structured.
    text = "".join(c["text"] for c in result["content"] if c["type"] == "text")
    assert json.loads(text) == structured


def test_tool_errors_arrive_as_is_error_results(session):
    # The 2026-07-28 spec classes an unknown tool as a protocol error, but the
    # SDK reports it as an isError result. Either way it must be actionable text
    # rather than a crashed process, which is what this pins.
    unknown = session.request("tools/call", {"name": "no_such_tool", "arguments": {}})
    if "result" in unknown:
        text = unknown["result"]["content"][0]["text"]
    else:
        text = unknown["error"]["message"]
    assert "Unknown tool" in text

    # A bad argument is a tool execution error the model can retry on.
    result = session.request("tools/call", {"name": "ingest_letterboxd_data", "arguments": {}})[
        "result"
    ]
    assert result["isError"] is True
    assert "username" in result["content"][0]["text"]


def test_ids_and_anchors_survive_a_real_round_trip(session):
    """A client can call ingest -> query -> feedback without any session state."""
    ingest = session.request(
        "tools/call", {"name": "ingest_letterboxd_data", "arguments": {"username": "x"}}
    )["result"]
    # Not a network test: the point is that a failing ingest reports isError and
    # the following stateless calls still work on the same process.
    assert ingest.get("isError") is True or ingest["structuredContent"]["total_events"] >= 0

    query = session.request(
        "tools/call",
        {
            "name": "query_embedding_space",
            "arguments": {"positive_anchor_movies": ["Toy Film 001"], "k": 2},
        },
    )["result"]
    film_id = query["structuredContent"]["results"][0]["film_id"]

    fb = session.request(
        "tools/call",
        {
            "name": "record_rl_feedback",
            "arguments": {"movie_id": film_id, "feedback_type": "accept"},
        },
    )["result"]
    assert fb["structuredContent"]["update_count"] >= 1
