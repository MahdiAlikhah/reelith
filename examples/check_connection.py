"""Check that an MCP client can actually reach the reelith server.

    uv run python examples/check_connection.py
    uv run python examples/check_connection.py --artifact data/artifacts/dev
    uv run python examples/check_connection.py --command "uv run --offline reelith"

Launches the server as a real subprocess over stdio — the same way your agent
does — and reports what works and what does not. Use it before blaming your
client config.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

HERE = Path(__file__).resolve().parent.parent
EXPECTED = ["ingest_letterboxd_data", "query_embedding_space", "record_rl_feedback"]


def child_env(artifact: Path, state_db: Path) -> dict[str, str]:
    """Minimal environment: clients often pass a stubbed env, so be explicit."""
    return {
        "REELITH_ARTIFACT_DIR": str(artifact),
        "REELITH_STATE_DB": str(state_db),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "PATH": os.environ.get("PATH", r"C:\Windows\system32;C:\Windows"),
    }


def root_cause(e: BaseException) -> str:
    """Unwrap ExceptionGroup/TaskGroup nesting to the error a human can act on."""
    seen = 0
    while isinstance(e, BaseExceptionGroup) and e.exceptions and seen < 8:
        e = e.exceptions[0]
        seen += 1
    return f"{type(e).__name__}: {e}"


async def check(params: StdioServerParameters) -> int:
    try:
        async with Client(params) as client:
            tools = sorted(t.name for t in (await client.list_tools()).tools)
            if not all(t in tools for t in EXPECTED):
                missing = [t for t in EXPECTED if t not in tools]
                print(f"FAIL  connected but missing tools: {missing}")
                return 1
            result = await client.call_tool(
                "query_embedding_space", {"positive_anchor_movies": ["__probe__"], "k": 1}
            )
    except Exception as e:
        print(f"FAIL  could not start or connect:\n  {root_cause(e)}")
        print(
            "\n  Run the command by hand to see the server's startup message:\n"
            f"    {params.command} {' '.join(params.args)}\n"
        )
        return 1

    print(f"OK    connected, {len(tools)} tools")
    extra = [t for t in tools if t not in EXPECTED]
    if extra:
        print(f"WARN  unexpected extra tools: {extra}")
    for name in tools:
        print(f"      - {name}")

    if result.is_error:
        text = result.content[0].text if result.content else ""
        print(f"FAIL  query returned an error: {text}")
        return 1

    payload = result.structured_content or {}
    reasons = {m["reason"] for m in payload.get("missing_anchors", [])}
    print(f"OK    query ran (probe anchor rejected as {reasons or 'resolved'})")
    print("\nBoth files the server needs are reachable. Your client config is correct.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default="fixtures/toy")
    parser.add_argument("--state", default=".demo/check.db")
    parser.add_argument(
        "--command",
        default=None,
        help="launch command to test, e.g. 'uv run --offline reelith' "
        "(default: the .venv entrypoint)",
    )
    args = parser.parse_args()

    artifact = Path(args.artifact).resolve()
    state_db = Path(args.state).resolve()
    state_db.parent.mkdir(parents=True, exist_ok=True)

    if args.command:
        parts = args.command.split()
        command, cmd_args = parts[0], parts[1:]
    else:
        exe = HERE / ".venv" / "Scripts" / "reelith.exe"
        if not exe.exists():
            exe = HERE / ".venv" / "bin" / "reelith"
        if not exe.exists():
            print(f"FAIL  no reelith entrypoint at {exe}\n  Run: uv sync")
            sys.exit(1)
        command, cmd_args = str(exe), []

    print(f"artifact: {artifact}")
    print(f"state   : {state_db}")
    print(f"command : {command} {' '.join(cmd_args)}\n")

    params = StdioServerParameters(
        command=command, args=cmd_args, env=child_env(artifact, state_db)
    )
    if not artifact.exists():
        print(f"FAIL  artifact directory does not exist: {artifact}")
        sys.exit(1)
    sys.exit(asyncio.run(check(params)))


if __name__ == "__main__":
    main()
