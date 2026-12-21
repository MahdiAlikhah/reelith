# Client configuration

Two files matter: the **system prompt** (governs the LLM's behavior) and the
**server registration** (tells the client how to launch `reelith`).

## 1. Pick an artifact and a state database

```bash
# If you have not built an artifact yet:
python -m reelith.prep build --dataset <hf-dataset> --outdir data/artifacts/dev
```

The server reads two environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `REELITH_ARTIFACT_DIR` | `~/.reelith/artifact` | directory holding `embeddings.bin`, `films.sidecar.parquet`, `meta.json` |
| `REELITH_STATE_DB` | `~/.reelith/user_state.db` | SQLite file for your history, policy vector and metadata cache |
| `TMDB_API_KEY` | unset | optional; without it no TMDB client is built and `api.themoviedb.org` is never contacted |
| `REELITH_ENABLE_LIVE_FILM_PAGES` | `1` | optional; set `0` to stop reading public Letterboxd film pages for titles outside the index |

Without `TMDB_API_KEY`, a title outside the local index still gets the free
live-film-page bridge; if that finds nothing either, the result says which
providers were unavailable instead of guessing.

Use absolute paths in client configs. If no artifact is found the server exits with
a message naming the path it tried and the command that builds one. To try the
server before building anything, point `REELITH_ARTIFACT_DIR` at the committed
synthetic fixture, `fixtures/toy`.

## 2. Register the server

### Claude Desktop

Edit `claude_desktop_config.json` (`~/Library/Application Support/Claude/` on macOS,
`%APPDATA%\Claude\` on Windows):

```json
{
  "mcpServers": {
    "reelith": {
      "command": "C:\\absolute\\path\\to\\reelith\\.venv\\Scripts\\reelith.exe",
      "env": {
        "REELITH_ARTIFACT_DIR": "C:\\absolute\\path\\to\\reelith\\data\\artifacts\\dev",
        "REELITH_STATE_DB": "C:\\absolute\\path\\to\\reelith\\data\\user_state.db",
        "TMDB_API_KEY": "optional"
      }
    }
  }
}
```

On macOS/Linux the command is `.venv/bin/reelith`. Any client that speaks MCP over
stdio works the same way: launch `reelith` with no arguments and talk the protocol
over stdin/stdout.

### Verify

Ask the client to list its tools. You should see five:

- `ingest_letterboxd_data`
- `query_embedding_space`
- `record_rl_feedback`
- `get_watch_history`
- `get_index_info`

If it fails, run `reelith` directly in a terminal: startup errors print there and
name the path or setting at fault. Or run the checker, which launches the server
as a real subprocess the way a client does:

```bash
uv run python examples/check_connection.py            # tests the default launch
uv run python examples/check_connection.py --command "uv run --offline reelith"
```

### DeepSeek Harness

DSH manages MCP servers through `@deepseek-ai/dsh-mcp-manager`, which the standard
desktop bundle **already mounts** as the `mcp-manager` row. Do not insert another
manager — target that row by id and give it a `servers` map. Add this item to
`~/.dsh/profiles/<profile>/cordis.patch.yml` (on Windows,
`C:\Users\<you>\.dsh\profiles\desktop\cordis.patch.yml`):

```yaml
- id: mcp-manager
  name: '@deepseek-ai/dsh-mcp-manager'
  inject: [credentials]
  config:
    servers:
      reelith:
        transport: stdio
        command: 'D:\projects\reelith\.venv\Scripts\reelith.exe'
        cwd: 'D:\projects\reelith'
        env:
          REELITH_ARTIFACT_DIR: 'D:\projects\reelith\data\artifacts\dev'
          REELITH_STATE_DB: 'D:\projects\reelith\data\user_state.db'
          TMDB_API_KEY: '${credential:TMDB_API_KEY}'
        startupTimeoutMs: 30000
```

`name` and `inject` are restated because a patch replaces the targeted row's whole
entry. Drop the `TMDB_API_KEY` line (and `inject`) if you already have a real
artifact and do not need imputation for unknown titles.

Restart DSH afterwards. The tools appear as
`mcp__reelith__ingest_letterboxd_data`, `mcp__reelith__query_embedding_space`, and
`mcp__reelith__record_rl_feedback`. The server's own `instructions` field becomes
prompt text automatically, so DSH does not need the system prompt pasted by hand —
though you can use the `persona` plugin if you want to reinforce it.

Two DSH-specific behaviors worth knowing:

- **Ambient environment is scrubbed before the child starts.** Names matching
  `KEY|PASSWORD|SECRET|TOKEN` and every `DSH_*` name are dropped. `TMDB_API_KEY`
  must be declared in `env:` as above (via `${credential:…}`, not copied literally);
  it will not be inherited from your shell.
- **The executable is spawned twice**: once for a short negotiation probe, once to
  serve. Both must be able to open the artifact and state database. If you see two
  processes briefly, that is normal.

## 3. Paste the system prompt

Copy the contents of [`SYSTEM-PROMPT.md`](SYSTEM-PROMPT.md) into the client's
custom-instructions / project-instructions field. The server also sends it as the
MCP `instructions` field on initialize; clients that surface that field will show
it automatically, but most do not apply it as a system prompt, so pasting is the
reliable route.

## Notes

- **stdio only.** No HTTP or SSE transport in V1.
- **Local only.** The server never calls an LLM. It makes network requests only to
  `letterboxd.com` (public scraping) and `api.themoviedb.org` (imputation, if a key
  is set). Both are skipped entirely for zip ingestion with a full artifact.
- **Your data stays in one file.** Everything persistent lives in `REELITH_STATE_DB`;
  delete it to reset history and learned preferences.
