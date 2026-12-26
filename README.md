# reelith

[![CI](https://github.com/MahdiAlikhah/reelith/actions/workflows/ci.yml/badge.svg)](https://github.com/MahdiAlikhah/reelith/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/reelith)](https://pypi.org/project/reelith/)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**A local, offline-first MCP server for grounded film recommendations from your Letterboxd, IMDb, or Trakt history.**

Tell your AI assistant what you're in the mood for — or who you're watching with. Instead of guessing movies from LLM memory, it hands anchor titles to a local Rust vector engine trained on **145M ratings across 159,093 films**, masks everything you've already seen, and returns real taste-matched picks with verifiable reasons. Your watch history never leaves your machine.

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

## Why use reelith

- **Grounded picks, zero hallucinations:** Every recommendation comes from real collaborative-filtering vectors (145M Letterboxd ratings), with engine-computed `because` (closest anchor) and `because_history` (closest 4★+/liked film) attribution.
- **Watchlist triage:** Pass `watchlist_only=True` to rank only films sitting on your Letterboxd, IMDb, or Trakt watchlist — with or without mood anchors.
- **Watch-Together group blend (2, 3, 4+ people):** Load friends once via `profile="name"`, then call `blend_with=["alex", "sam", ...]`. Masks the union of everyone's watched films, prioritizes shared watchlists, scores by least-misery overlap (`0.5·mean + 0.5·min`), and returns per-person `group_fit`.
- **No account required — or full history from Letterboxd, IMDb & Trakt:** Start in 10 seconds by naming 5 favorite films (`five_films` prompt), or load your full history from Letterboxd (`.zip` or public username), IMDb (`.csv` ratings or watchlist), or Trakt (`.zip`/`.json`/`.csv`), resolving directly by `imdb_id` and `tmdb_id`.
- **Local taste profile & blind spots:** Inspect your top genres, decades, favorite directors, and unseen films by directors you love (`get_taste_profile`) — 100% local, zero network.
- **Fresh releases + optional streaming filters:** Weekly fold-in deltas (`delta.parquet`) add recent releases into the frozen vector space without retraining. Set `TMDB_API_KEY` to unlock JustWatch streaming availability (`watch_region`, `streaming_provider`) and on-the-fly `live_discover=True` for brand-new films.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (ships prebuilt Rust wheels — no compiler needed).

```bash
uvx reelith doctor --fetch   # downloads the ~59 MB index visibly and verifies your setup
```

Add `reelith` to Claude Code:

```bash
claude mcp add reelith -- uvx reelith
```

Or drop this into any stdio MCP client config:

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

First run caches the `data-v2` index (~59 MB) in `~/.reelith/artifact/` and local state in `~/.reelith/user_state.db`. After that, queries run offline off mmap'd vectors in milliseconds.

## MCP surface (for agents & integrations)

`reelith` exposes **6 structured-output tools** over stdio, plus MCP `instructions` that teach the client how to route moods into anchor films:

| Tool | Use it when the user asks... | Key parameters |
|---|---|---|
| `ingest_letterboxd_data` | "Load my Letterboxd / IMDb / Trakt history" or "add my friend Alex" | `username` **or** `local_zip_path` (`.zip`/`.csv`/`.json`), `profile="default"` |
| `query_embedding_space` | "Recommend something like X", "here are 5 films I love", "pick from my watchlist", "what should we watch together?", "what's on Netflix US?" | `positive_anchor_movies`, `negative_anchor_movies`, `director`, `genre`, `year_min`/`year_max`, `runtime_max_minutes`, `watchlist_only`, `blend_with`, `watch_region`, `streaming_provider`, `live_discover` |
| `record_rl_feedback` | "More like that", "not for me", or "I've already seen it" | `movie_id` (`film_id` from results), `feedback_type` (`accept` \| `reject_dislike` \| `reject_seen_it`) |
| `get_watch_history` | "What did I watch recently?", "what did I rate highest?", "have I seen X?" | `limit=20` |
| `get_taste_profile` | "What's my taste profile?", "who are my top directors?", "what are my blind spots?" | `profile="default"`, `top_n=5` |
| `get_index_info` | Check index size, metadata filter coverage, watchlist count, or loaded friend `profiles` | *(none)* |

Also exposes prompts (`five_films`, `recommend`, `onboard`) and read-only resources (`reelith://index`, `reelith://history`, `reelith://taste`, `reelith://films/{slug}`).

## How it works

```
your mood / group request
   │
   ▼
client LLM (Claude, Cursor, ...)        ← semantic router, turns vibes into anchor titles
   │  MCP over stdio
   ▼
Python MCP server  ──────────────┐
   │                             │
   ▼                             ▼
Rust/PyO3 vector engine      SQLite local state
(cosine + Hilbert + Lehmer)  (history, profiles, watchlists, policy, cache)
```

- **Taste math:** Positive/negative anchor films blend with your taste vector `s_t` (initialized from rated/liked watches via asymmetric signed weights). Group queries (`blend_with`) re-rank around least-misery overlap across every participant's `s_i`.
- **Search:** Exact cosine over 159k+ unit vectors in Rust, then temperature-controlled score-weighted sampling over the Hilbert-ordered top-*m* neighborhood (collapses to greedy as τ → 0).
- **Feedback loop:** `accept` and `reject_dislike` shift `s_t` and cool exploration temperature; `reject_seen_it` masks the film without moving taste.

## Good to know

- **Exports vs. username:** Local exports — Letterboxd `.zip` (diary, ratings, watched, likes, watchlist), IMDb `.csv` (ratings or watchlist), and Trakt `.zip`/`.json`/`.csv` — are the sanctioned, markup-proof path. Passing a public Letterboxd `username` scrapes `/films/diary/`, `/films/ratings/`, and `/watchlist/` (which Letterboxd's terms restrict) and falls back to the 100-entry public RSS feed if blocked.
- **Metadata & freshness:** `data-v2` covers 159,093 films with `year` (99.9%), `runtime_minutes` (96%), `director` (95%), `genres` (96%), `cast` (89%), `imdb_id` (95%), and `tmdb_id` (100%). Optional weekly `delta.parquet` refreshes append recent releases automatically; upgrading from `data-v1` rebinds existing history by slug.
- **Unknown titles & optional TMDB:** Unindexed anchors are bridged via live Letterboxd film pages (or TMDB if `TMDB_API_KEY` is set) or returned honestly in `missing_anchors`. Setting `TMDB_API_KEY` also enables JustWatch streaming availability (`watch_region` / `streaming_provider`) and `live_discover=True`.
- **Env overrides:** `REELITH_HOME`, `REELITH_ARTIFACT_DIR`, `REELITH_STATE_DB`, `REELITH_BUNDLE_URL`, `REELITH_DELTA_URL`, `REELITH_NO_BOOTSTRAP=1`, `REELITH_ENABLE_LIVE_FILM_PAGES=0`, `TMDB_API_KEY`.

## Develop

```bash
uv sync                                   # build the Rust extension locally
uv run pytest                             # offline test suite
cargo test --offline                      # Rust engine tests
uv run python examples/quickstart.py      # end-to-end demo on the toy fixture
```

Dataset builds and weekly fold-in live in the optional `prep` group (`uv sync --group prep`) — see [docs/FULL-BUILD.md](docs/FULL-BUILD.md), [docs/OFFLINE-BUILD.md](docs/OFFLINE-BUILD.md), and [docs/QUALITY.md](docs/QUALITY.md).

## License

Code is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE) — free for personal, hobby, research, and educational use. Commercial use requires a paid license from the maintainer (covers the software only; see [`NOTICE`](NOTICE)).

The recommendation index is separate and not covered by any commercial code license: `data-v2` is derived from Titouan Mokrani's [Letterboxd 145M ratings dataset](https://huggingface.co/datasets/titouann/letterboxd-140M-movies-ratings-2026) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)); `data-v1` (and the offline fallback rebuild) uses the [10M dataset](https://huggingface.co/datasets/titouann/letterboxd-10m-movies-ratings-2025) ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)).

reelith is not affiliated with or endorsed by Letterboxd, TMDB, or IMDb.

<!-- mcp-name: io.github.MahdiAlikhah/reelith -->
