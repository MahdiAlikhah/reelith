"""Artifact build CLI: `python -m reelith.prep <command>`."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def cmd_fixture(args: argparse.Namespace) -> int:
    from reelith.prep.fixture_gen import build_fixture

    path = build_fixture(args.outdir)
    print(f"wrote toy fixture -> {path}")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    from reelith.prep.build import build

    meta = build(dataset=args.dataset, outdir=Path(args.outdir), seed=args.seed)
    print(f"wrote artifacts -> {args.outdir}  ({meta})")
    return 0


def cmd_letterboxd(args: argparse.Namespace) -> int:
    from reelith.prep.letterboxd import build_letterboxd

    meta = build_letterboxd(
        args.raw,
        Path(args.outdir),
        dim=args.dim,
        min_ratings=args.min_ratings,
        max_films=args.max_films,
        seed=args.seed,
    )
    print(f"wrote artifacts -> {args.outdir}  ({meta})")
    return 0


def cmd_fetch_letterboxd(args: argparse.Namespace) -> int:
    """Download the ratings parquet from HuggingFace into data/raw/."""
    import httpx

    url = (
        f"https://huggingface.co/datasets/{args.dataset}/resolve/main/train.parquet"
    )
    dest = Path(args.raw)
    if dest.exists():
        print(f"already present: {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {args.dataset} -> {dest}")
    with httpx.stream("GET", url, timeout=600.0, follow_redirects=True) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1 << 20):
                f.write(chunk)
    print(f"done: {dest.stat().st_size / 1e6:.0f} MB")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m reelith.prep")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fixture", help="write the deterministic toy fixture")
    f.add_argument("--outdir", default="fixtures/toy")
    f.set_defaults(func=cmd_fixture)

    b = sub.add_parser("build", help="build artifacts from a Hugging Face dataset")
    b.add_argument("--dataset", required=True)
    b.add_argument("--outdir", required=True)
    b.add_argument("--seed", type=int, default=42)
    b.set_defaults(func=cmd_build)

    fl = sub.add_parser(
        "fetch-letterboxd", help="download the Letterboxd ratings parquet"
    )
    fl.add_argument(
        "--dataset", default="titouann/letterboxd-10m-movies-ratings-2025"
    )
    fl.add_argument("--raw", default="data/raw/lb10m/train.parquet")
    fl.set_defaults(func=cmd_fetch_letterboxd)

    lb = sub.add_parser(
        "letterboxd", help="build artifacts from the Letterboxd ratings parquet"
    )
    lb.add_argument("--raw", default="data/raw/lb10m/train.parquet")
    lb.add_argument("--outdir", required=True)
    lb.add_argument("--dim", type=int, default=64)
    lb.add_argument("--min-ratings", type=int, default=3)
    lb.add_argument("--max-films", type=int, default=None)
    lb.add_argument("--seed", type=int, default=42)
    lb.set_defaults(func=cmd_letterboxd)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
