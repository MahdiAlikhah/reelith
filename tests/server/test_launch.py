"""The server must survive how a real MCP client launches it.

DSH and other clients spawn the child with a scrubbed environment and may request
a protocol version we do not implement. Both are easy to break silently.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def launch(
    payload: str, env: dict[str, str], exe: Path, expect: set[int], timeout: float = 90
) -> dict:
    """Send `payload` and collect replies by id until every `expect` id has arrived.

    stdin stays open meanwhile: on EOF the SDK cancels in-flight handlers, so
    closing it right after writing can drop the last reply.
    """
    out = {}
    with subprocess.Popen(
        [str(exe)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    ) as proc:
        watchdog = threading.Timer(timeout, proc.kill)  # a silent server must not hang CI
        watchdog.start()
        try:
            proc.stdin.write(payload)
            proc.stdin.flush()
            for line in proc.stdout:
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "id" in msg:
                    out[msg["id"]] = msg
                if expect <= out.keys():
                    break
            proc.stdin.close()
            proc.wait()
        finally:
            watchdog.cancel()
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

    replies = launch(payload, env, reelith_exe, expect={1, 2})
    tools = [t["name"] for t in replies[2]["result"]["tools"]]
    assert sorted(tools) == [
        "get_index_info",
        "get_taste_profile",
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

    replies = launch(payload, env, reelith_exe, expect={1})
    assert 1 in replies, "server did not answer initialize"
    assert "error" not in replies[1], replies[1].get("error")
    assert replies[1]["result"]["protocolVersion"]
