"""The server must survive how a real MCP client launches it.

DSH and other clients spawn the child with a scrubbed environment and may request
a protocol version we do not implement. Both are easy to break silently.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def launch(payload: str, env: dict[str, str], exe: Path, timeout: float = 90) -> str:
    proc = subprocess.run(
        [str(exe)], input=payload, capture_output=True, text=True, env=env, timeout=timeout
    )
    return proc.stdout


def messages(stdout: str) -> dict:
    out = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" in msg:
            out[msg["id"]] = msg
    return out


def test_works_with_scrubbed_env(tmp_dir, reelith_exe):
    """A client that passes only what it was configured with must still work."""
    env = {
        "REELITH_ARTIFACT_DIR": str(ROOT / "fixtures" / "toy"),
        "REELITH_STATE_DB": str(tmp_dir / "scrub.db"),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
    }
    payload = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "probe", "version": "1"},
                },
            }
        )
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        + "\n"
    )

    replies = messages(launch(payload, env, reelith_exe))
    tools = [t["name"] for t in replies[2]["result"]["tools"]]
    assert sorted(tools) == [
        "get_index_info",
        "get_watch_history",
        "ingest_letterboxd_data",
        "query_embedding_space",
        "record_rl_feedback",
    ]


def test_negotiates_down_when_client_prefers_newer(tmp_dir, reelith_exe):
    """A client offering a revision we lack must still connect on ours."""
    env = {
        "REELITH_ARTIFACT_DIR": str(ROOT / "fixtures" / "toy"),
        "REELITH_STATE_DB": str(tmp_dir / "proto.db"),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
    }
    payload = (
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2026-07-28",  # newer than this SDK implements
                    "capabilities": {},
                    "clientInfo": {"name": "probe", "version": "1"},
                },
            }
        )
        + "\n"
    )

    replies = messages(launch(payload, env, reelith_exe))
    assert 1 in replies, "server did not answer initialize"
    assert "error" not in replies[1], replies[1].get("error")
    assert replies[1]["result"]["protocolVersion"]
