"""First-run bootstrap: fetch the index automatically instead of failing.

A bare install ships without the vector index, and the default path used to be a
hard startup error telling the user to run prep commands. Users should never see
that.

Two sources, cheapest first:

* **Bundle** — the three runtime files (~40 MB) from `BUNDLE_URL`. No build step.
* **Rebuild** — the public Letterboxd ratings dump (~107 MB), then embed. Only
  used when the bundle is unreachable, so a self-hoster or a new release can
  still bootstrap without publishing a bundle.

The build is the fallback rather than the default because it costs ~2.5x the bytes
and ~30s of CPU for the same result.

Opt out with REELITH_NO_BOOTSTRAP=1 (offline or CI runs), which restores the old
loud failure.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from pathlib import Path

DATASET = "titouann/letterboxd-10m-movies-ratings-2025"
RAW_NAME = "train.parquet"
ARTIFACT_NAME = "artifact"
BAR_WIDTH = 28

#: Files the server actually opens at runtime. `train.parquet` is a build input
#: and is never needed once these exist.
BUNDLE_FILES = ("embeddings.bin", "films.sidecar.parquet", "meta.json")
DELTA_FILE = "delta.parquet"

#: Where the prebuilt index lives. Tagged `data-vN` independently of code
#: releases, so a code-only release never breaks this URL for existing installs.
#: Override with REELITH_BUNDLE_URL to point at a mirror or another tag.
BUNDLE_URL = "https://github.com/MahdiAlikhah/reelith/releases/download/data-v2"


def default_log(message: str) -> None:
    """Progress goes to stderr: stdout is the MCP stdio protocol channel."""
    print(message, file=sys.stderr, flush=True)


def home() -> Path:
    explicit = os.environ.get("REELITH_HOME")
    return Path(explicit).expanduser() if explicit else Path.home() / ".reelith"


def bootstrap_disabled() -> bool:
    return os.environ.get("REELITH_NO_BOOTSTRAP", "").strip().lower() in {"1", "true", "yes"}


def bundle_url() -> str:
    return os.environ.get("REELITH_BUNDLE_URL", BUNDLE_URL).rstrip("/")


def delta_url() -> str | None:
    raw = os.environ.get("REELITH_DELTA_URL")
    if raw is not None:
        cleaned = raw.strip()
        return None if cleaned.lower() in {"", "0", "false", "no", "off", "none"} else cleaned
    return f"{bundle_url()}/{DELTA_FILE}"


def refresh_delta(
    artifact_dir: str | Path,
    *,
    max_age_hours: float = 24.0,
    timeout: float = 10.0,
    log=default_log,
) -> bool:
    """Best-effort fetch of optional `delta.parquet`; never fails startup on 404/offline."""
    if bootstrap_disabled():
        return False
    url = delta_url()
    if not url:
        return False
    dest = Path(artifact_dir) / DELTA_FILE
    if dest.exists() and max_age_hours > 0:
        age_hours = (time.time() - dest.stat().st_mtime) / 3600.0
        if age_hours < max_age_hours:
            return False
    try:
        import httpx

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as r:
            if r.status_code == 404:
                return False
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes(chunk_size=1 << 18):
                    f.write(chunk)
        tmp.replace(dest)
        return True
    except Exception:
        return False


def default_artifact_dir() -> Path:
    return home() / ARTIFACT_NAME


def is_complete(artifact_dir: Path) -> bool:
    return all((artifact_dir / name).exists() for name in BUNDLE_FILES)


def looks_valid(artifact_dir: Path) -> bool:
    """Cheap integrity check: right files, parseable meta, non-trivial sizes."""
    if not is_complete(artifact_dir):
        return False
    try:
        meta = json.loads((artifact_dir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(meta, dict) or not meta.get("dim") or not meta.get("films"):
        return False
    # A truncated embeddings.bin would fail later in the engine with a worse error.
    expected = int(meta["films"]) * int(meta["dim"]) * 4
    actual = (artifact_dir / "embeddings.bin").stat().st_size
    return actual >= expected



def progress_bar(done: int, total: int | None, *, width: int = BAR_WIDTH) -> str:
    """`[####----]  42%  46/110 MB`. Indeterminate when the server sends no length."""
    if not total:
        return f"[{'#' * (width // 3):<{width}}] {done / 1e6:.0f} MB"
    frac = min(1.0, done / total)
    filled = int(frac * width)
    # Small files (meta.json) round to 0/0 MB, which reads as a broken bar.
    if total < 1e6:
        size = f"{done}/{total} B"
    else:
        size = f"{done / 1e6:.0f}/{total / 1e6:.0f} MB"
    return f"[{'#' * filled}{'-' * (width - filled)}] {frac * 100:3.0f}%  {size}"


def build_if_missing(artifact_dir: str | Path | None = None, *, log=default_log) -> Path:
    """Ensure an artifact exists, returning its directory.

    Raises RuntimeError with an actionable message when it cannot be obtained.
    """
    target = Path(artifact_dir) if artifact_dir else default_artifact_dir()
    if looks_valid(target):
        return target
    if bootstrap_disabled():
        raise RuntimeError(
            f"no artifact at {target} and REELITH_NO_BOOTSTRAP is set.\n"
            f"Build one with: python -m reelith.prep letterboxd --outdir {target}"
        )

    started = time.time()
    log(f"Fetching the recommendation index into {target}")
    # A half-finished artifact must not be mistaken for a good one.
    problems = []
    if _try_bundle(target, log=log):
        if looks_valid(target):
            log(f"Index ready at {target} ({time.time() - started:.0f}s)")
            return target
        problems.append("downloaded bundle failed its size check")

    log("Falling back to building from the ratings dataset ...")
    try:
        _build_from_dataset(target, log=log)
    except Exception as e:  # network, disk, corrupt download
        raise RuntimeError(
            f"could not prepare the index at {target}: {e}\n"
            + (f"({'; '.join(problems)})\n" if problems else "")
            + "Run it by hand to see the full error:\n"
            "  python -m reelith.prep fetch-letterboxd\n"
            f"  python -m reelith.prep letterboxd --outdir {target}"
        ) from e
    if not looks_valid(target):
        raise RuntimeError(f"build finished but {target} is incomplete")
    log(f"Index ready at {target} ({time.time() - started:.0f}s)")
    return target


def _try_bundle(target: Path, *, log=default_log) -> bool:
    """Download the three runtime files. False (not an error) if unavailable."""
    base = bundle_url()
    try:
        target.mkdir(parents=True, exist_ok=True)
        total = 0
        for i, name in enumerate(BUNDLE_FILES, 1):
            dest = target / name
            if dest.exists():
                continue
            log(f"[{i}/{len(BUNDLE_FILES)}] {name}")
            _fetch(f"{base}/{name}", dest, log=log)
            total += dest.stat().st_size
        return True
    except Exception as e:
        log(f"Bundle unavailable ({type(e).__name__}: {e})")
        return False


def _build_from_dataset(target: Path, *, log=default_log) -> None:
    from reelith.prep.letterboxd import build_letterboxd

    raw = home() / RAW_NAME
    if not raw.exists() or raw.stat().st_size < 1_000_000:
        _fetch(f"https://huggingface.co/datasets/{DATASET}/resolve/main/{RAW_NAME}", raw, log=log)
    else:
        log(f"Using the cached ratings dataset at {raw}")
    log("Building the index (about 30s) ...")
    with contextlib.redirect_stdout(sys.stderr):
        build_letterboxd(raw, target, verbose=True)


def _fetch(url: str, dest: Path, *, log=default_log) -> None:
    """Stream to `<dest>.part`, then rename. Rejects short reads."""
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, timeout=600.0, follow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0) or None
        done = 0
        last = 0.0
        with tmp.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                # Throttle redraws so a fast link does not spam the log.
                now = time.monotonic()
                if now - last > 0.2 or (total and done >= total):
                    log(progress_bar(done, total))
                    last = now
    if total and done != total:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download truncated: got {done} of {total} bytes for {dest.name}")
    tmp.replace(dest)
