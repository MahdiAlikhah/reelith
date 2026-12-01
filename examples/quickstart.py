"""Drive the three MCP tools end to end without configuring a client.

    uv run python examples/quickstart.py

Uses the committed synthetic fixture by default, so it needs no network and no
API key. Point --artifact at a real artifact for real recommendations.
"""

from __future__ import annotations

import argparse
import asyncio
import zipfile
from pathlib import Path

from mcp import Client

from reelith.context import build_context
from reelith.server import create_server, set_context

# Slugs that exist in fixtures/toy, so ingest resolves them offline.
DIARY = (
    "Date,Name,Year,Letterboxd URI\n"
    "2024-01-02,Toy Film 000,1950,https://letterboxd.com/film/toy-film-000/\n"
    "2024-02-02,Toy Film 001,1951,https://letterboxd.com/film/toy-film-001/\n"
    "2024-03-02,Toy Film 005,1955,https://letterboxd.com/film/toy-film-005/\n"
)


def make_zip(directory: Path) -> Path:
    path = directory / "letterboxd-export.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("diary.csv", DIARY.encode("utf-8-sig"))
    return path


async def demo(artifact: str, state_db: Path) -> None:
    ctx = build_context(artifact, state_db)
    set_context(ctx)
    try:
        workdir = state_db.parent
        archive = make_zip(workdir)
        async with Client(create_server()) as client:
            ingest = await client.call_tool(
                "ingest_letterboxd_data", {"local_zip_path": str(archive)}
            )
            print("ingest  ", ingest.structured_content)

            query = await client.call_tool(
                "query_embedding_space",
                {"positive_anchor_movies": ["Toy Film 000"], "k": 5},
            )
            payload = query.structured_content
            print(f"query    {len(payload['results'])} results (mode={payload['mode']})")
            for rank, r in enumerate(payload["results"], 1):
                print(f"  {rank}. {r['title']:<16} {r['year']}  {r['score']:+.4f}")

            first = payload["results"][0]["film_id"]
            feedback = await client.call_tool(
                "record_rl_feedback",
                {"movie_id": first, "feedback_type": "accept"},
            )
            print("feedback ", feedback.structured_content)
            print("\nTemperature falls as feedback accrues; 0.15 is the start.")
    finally:
        ctx.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", default="fixtures/toy")
    parser.add_argument(
        "--state",
        default=".demo/demo.db",
        help="SQLite path (default: .demo/demo.db, deleted between runs if you remove it)",
    )
    args = parser.parse_args()

    state_db = Path(args.state)
    state_db.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(demo(args.artifact, state_db))


if __name__ == "__main__":
    main()
