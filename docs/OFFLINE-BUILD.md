# Offline builds

This machine's sandbox blocks TLS from child processes, so `pip`/`uv`/`cargo`
cannot reach PyPI or crates.io even though DNS and TCP resolve. Every build runs
from local caches.

## Commands

```bash
export UV_CACHE_DIR=.uv-cache      # uv cache must live in the workspace
export CARGO_NET_OFFLINE=true

uv sync --offline
uv run --offline pytest
cargo test --offline -p reelith-engine
cargo clippy --offline --workspace --all-targets -- -D warnings
```

## Rebuilding the extension

`uv sync --offline` reuses a cached wheel, so Rust changes are invisible to
Python until the extension is rebuilt:

```bash
rm src/reelith/_engine.pyd
uv sync --offline --reinstall-package reelith
```

## Pinned-by-circumstance

`pyo3` is pinned to `0.22` because that is the version present in the local
cargo cache. With working network, upgrade to `0.30` (`Cargo.toml`
`[workspace.dependencies]`) and re-run the suite.

## Build dependencies

Building an artifact needs **scipy** (sparse matrix and truncated SVD). It is a
binary wheel, so it installs offline from the uv cache once fetched, but it must
be present: the old "numpy only" build path is gone.

`umap-learn`, `implicit` and `pandas` are still optional. UMAP is used when
available; otherwise the reduction falls back to a seeded random projection, and
the sparse SVD path does not need them at all.

