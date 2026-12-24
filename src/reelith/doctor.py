"""`reelith doctor`: check the install before wiring it into a client.

First run downloads ~40 MB, and in an MCP client that progress goes to a stderr
stream most hosts never show. `reelith doctor` does the same work in a terminal,
where the user can actually see what failed.
"""

from __future__ import annotations

import sys

from reelith import bootstrap


def _ok(msg: str) -> None:
    print(f"  ok    {msg}")


def _bad(msg: str) -> None:
    print(f"  FAIL  {msg}")


def _warn(msg: str) -> None:
    print(f"  warn  {msg}")


def run(*, fetch: bool = False) -> int:
    """Returns a shell exit code: 0 healthy, 1 needs attention."""
    failures = 0

    print("reelith doctor\n")

    # 1. Engine extension present (the wheel should have shipped it).
    try:
        from reelith import _engine  # noqa: F401

        _ok("vector engine loaded")
    except Exception as e:
        _bad(f"vector engine missing ({e})")
        failures += 1

    # 2. Index present, and does it survive the size check?
    target = bootstrap.default_artifact_dir()
    print(f"\n  home: {bootstrap.home()}")
    if fetch and not bootstrap.bootstrap_disabled():
        if not bootstrap.looks_valid(target):
            try:
                bootstrap.build_if_missing(target)
            except RuntimeError as e:
                _bad(str(e))
                failures += 1
        if bootstrap.looks_valid(target):
            bootstrap.refresh_delta(target, max_age_hours=0)
    if bootstrap.looks_valid(target):
        import json

        meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
        extra = ""
        delta = target / bootstrap.DELTA_FILE
        if delta.exists():
            import pyarrow.parquet as pq

            extra = f" (+{pq.read_metadata(delta).num_rows} folded-in delta films)"
        _ok(f"index ready: {meta.get('films')} films x {meta.get('dim')} dims{extra}")
    elif bootstrap.is_complete(target):
        _warn("index present but looks truncated; it will be rebuilt")
        failures += 1
    else:
        _warn(f"index not built yet at {target}")

    # 3. Can we reach the bundle host?
    url = bootstrap.bundle_url()
    print(f"\n  bundle: {url}")
    bundle_ok = False
    try:
        import httpx

        r = httpx.get(f"{url}/meta.json", timeout=15.0, follow_redirects=True)
        if r.status_code == 200:
            _ok("bundle reachable")
            bundle_ok = True
        elif r.status_code in (401, 403, 404):
            # 401/403 mean the repo is private or absent, not merely missing.
            _warn(f"bundle not published ({r.status_code}); first run builds it locally")
        else:
            _warn(f"bundle answered {r.status_code}; first run may fall back")
    except Exception as e:
        _warn(f"bundle unreachable ({type(e).__name__}); first run will fall back")

    if bootstrap.bootstrap_disabled():
        _warn("REELITH_NO_BOOTSTRAP is set: nothing will be downloaded automatically")
        if not bootstrap.looks_valid(target):
            failures += 1

    print()
    if failures:
        print(f"{failures} problem(s). Fix them, then re-run `reelith doctor`.")
        print(f"Or build the index by hand: python -m reelith.prep letterboxd --outdir {target}")
        return 1
    if not bootstrap.looks_valid(target):
        # Nothing is broken: the first real request will fetch or build the index.
        print("Ready. The index is not built yet; the first request will download it.")
        if not bundle_ok:
            print("The bundle is not published, so that first request costs ~107 MB.")
    else:
        print("Looks good.")
    print("\nAdd this to your MCP client:")
    print('  { "mcpServers": { "reelith": { "command": "uvx", "args": ["reelith"] } } }')
    return 0


def main() -> None:
    sys.exit(run(fetch="--fetch" in sys.argv[1:]))
