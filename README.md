# reelith

[![CI](https://github.com/MahdiAlikhah/reelith/actions/workflows/ci.yml/badge.svg)](https://github.com/MahdiAlikhah/reelith/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/reelith)](https://pypi.org/project/reelith/)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

A local, offline-capable film recommender for your Letterboxd history, exposed as an MCP server.

Tell your AI client what you're in the mood for. It picks a few anchor films (*Fight Club*, *Nightcrawler*) and hands them to a local Rust vector engine trained on 10M+ Letterboxd ratings — so recommendations come from real taste math over your history, not an LLM guessing from memory. Nothing about your taste leaves your machine.

<p align="center">
  <a href="https://reelith.go.altare.global/">
    <img src="docs/reelith-demo.gif" width="800"
         alt="Reelith demo: a full Letterboxd history goes in, one pick for tonight comes out — Come and See — and saying 'not tonight' re-ranks the slate around your taste">
  </a>
</p>

<p align="center">
  <a href="https://reelith.go.altare.global/">
    <img src="https://img.shields.io/badge/Try_the_Live_Demo-reelith.go.altare.global-2ea44f?style=for-the-badge" alt="Try the Live Demo">
  </a>
</p>

## Quick start

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/) (ships prebuilt Rust wheels — no compiler needed).

```bash
uvx reelith doctor --fetch   # downloads the ~40 MB index visibly and checks your setup
```

Then register `uvx reelith` in your MCP client:

```bash
claude mcp add reelith -- uvx reelith
```

Or drop this into any stdio MCP config:

```json
{ "mcpServers": { "reelith": { "command": "uvx", "args": ["reelith"] } } }
```

<details>
<summary>Configs for Claude Desktop, Cursor, VS Code, Codex, Gemini CLI, and pip</summary>

- **Claude Desktop** (`claude_desktop_config.json`, restart after editing): `{ "mcpServers": { "reelith": { "command": "uvx", "args": ["reelith"] } } }`
- **Cursor** (`~/.cursor/mcp.json`): same JSON as above
- **Gemini CLI** (`~/.gemini/settings.json`): same JSON as above
- **VS Code** (`.vscode/mcp.json`): `{ "servers": { "reelith": { "type": "stdio", "command": "uvx", "args": ["reelith"] } } }`
- **Codex CLI**: `codex mcp add reelith -- uvx reelith`
- **DeepSeek Harness** (`cordis.patch.yml`): `- id: reelith` / `command: 'uvx'` / `args: ['reelith']`
- **Without `uvx`**: `pip install reelith` (needs a Rust toolchain), then use `"command": "reelith"` with no args.

See [docs/client-config.md](docs/client-config.md) for env vars and [docs/SYSTEM-PROMPT.md](docs/SYSTEM-PROMPT.md) if your client doesn't apply MCP `instructions` automatically.

</details>

The first run caches the 138k-film vector index (~40 MB) in `~/.reelith/artifact/` and your local state in `~/.reelith/user_state.db`. After that, queries run offline off mmap'd vectors. If the prebuilt bundle is unreachable, reelith rebuilds it automatically from the public 10M ratings dataset.

## How it works

```
your mood
   │
   ▼
client LLM (Claude, Cursor, ...)        ← semantic router, picks anchor films
   │  MCP over stdio
   ▼
Python MCP server  ──────────────┐
   │                             │
   ▼                             ▼
Rust/PyO3 vector engine      SQLite local state
(cosine + Hilbert + Lehmer)  (history, policy, cache)
```

- **Anchors → vector:** Positive and negative anchor films blend with your learned taste vector `s_t` (initialized from your rated/liked history).
- **Search:** Cosine similarity across 138k films, then score-weighted sampling without replacement over the Hilbert-ordered top-*m* neighborhood (tunable temperature, collapses to greedy as τ → 0).
- **Feedback:** `accept` and `reject_dislike` move `s_t` and decay temperature; `reject_seen_it` masks the film without shifting taste.

## MCP surface

| Tool | What it does |
|---|---|
| `ingest_letterboxd_data(username \| local_zip_path)` | Load history from an export `.zip` or public username (pass one). |
| `query_embedding_space(positive_anchor_movies, ...)` | Recommend films near anchor titles, with optional negatives, filters, and `include_watched`. |
| `record_rl_feedback(movie_id, feedback_type)` | `accept`, `reject_dislike`, or `reject_seen_it`. |
| `get_watch_history(limit)` | Your logged watches and ratings, newest first. |
| `get_index_info()` | Index size and per-field metadata coverage. |

Also exposes prompts (`recommend`, `onboard`) and read-only resources (`reelith://index`, `reelith://history`, `reelith://films/{slug}`).

## Good to know

- **Zip vs. username:** The Letterboxd export `.zip` (reads diary, ratings, watched, and likes) is the sanctioned, markup-proof path. Passing a public `username` scrapes `/films/diary/` and `/films/ratings/` (which Letterboxd's terms restrict) and falls back to the 100-entry public RSS feed if blocked.
- **Metadata in `data-v1`:** The current index has `year` for 22,289 of 138,016 films and no director, runtime, or genre fields yet. Filters return an explicit `filter_note` rather than silently returning nothing.
- **Unknown titles:** Films outside the index are bridged via live Letterboxd film pages (and optionally TMDB if you set `TMDB_API_KEY`) or reported in `missing_anchors` — never invented.
- **Overrides:** `REELITH_HOME`, `REELITH_ARTIFACT_DIR`, `REELITH_STATE_DB`, `REELITH_BUNDLE_URL`, `REELITH_NO_BOOTSTRAP=1`, `REELITH_ENABLE_LIVE_FILM_PAGES=0`.

## Develop

```bash
uv sync                                   # build the Rust extension locally
uv run pytest                             # offline test suite
cargo test --offline                      # Rust engine tests
uv run python examples/quickstart.py      # end-to-end demo on the toy fixture
```

Dataset builds live in the optional `prep` group (`uv sync --group prep`) — see [docs/FULL-BUILD.md](docs/FULL-BUILD.md), [docs/OFFLINE-BUILD.md](docs/OFFLINE-BUILD.md), and [docs/QUALITY.md](docs/QUALITY.md).

## License

Code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE) — free for personal, hobby, research, and educational use. Commercial use requires a paid license from the maintainer (covers the software only; see [`NOTICE`](NOTICE)).

The recommendation index is separate and not covered by any commercial code license: `data-v1` (and local rebuilds) is derived from Titouan Mokrani's [Letterboxd 10M ratings dataset](https://huggingface.co/datasets/titouann/letterboxd-10m-movies-ratings-2025) ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)), factorized into 64-d vectors with titles from film slugs; the upcoming `data-v2` uses the [145M dataset](https://huggingface.co/datasets/titouann/letterboxd-140M-movies-ratings-2026) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).

reelith is not affiliated with or endorsed by Letterboxd.
