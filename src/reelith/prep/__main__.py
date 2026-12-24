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


def cmd_fetch_v2(args: argparse.Namespace) -> int:
    from reelith.prep.v2 import fetch_v2

    path = fetch_v2(dest=args.raw, dataset=args.dataset)
    print(f"v2 parquets ready in {path}")
    return 0


def cmd_inspect_v2(args: argparse.Namespace) -> int:
    import json

    from reelith.prep.v2 import inspect_v2

    print(json.dumps(inspect_v2(args.raw), indent=2))
    return 0


def cmd_v2(args: argparse.Namespace) -> int:
    from reelith.prep.v2 import build_v2

    meta = build_v2(
        args.raw,
        Path(args.outdir),
        dim=args.dim,
        min_ratings=args.min_ratings,
        sample_users=args.sample_users,
        max_ratings=args.max_ratings,
        seed=args.seed,
    )
    print(f"wrote artifacts -> {args.outdir}  ({meta})")
    return 0


def cmd_foldin(args: argparse.Namespace) -> int:
    from reelith.foldin import build_delta
    from reelith.oov import TmdbClient

    out = Path(args.out) if args.out else Path(args.base) / "delta.parquet"
    stats = build_delta(
        args.base,
        out,
        tmdb=TmdbClient(),
        since=args.since,
        until=args.until,
        days=args.days,
        min_votes=args.min_votes,
        max_films=args.max_films,
        max_pages=args.max_pages,
        existing=args.existing,
    )
    print(f"wrote fold-in delta -> {out}  ({stats})")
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

    fv2 = sub.add_parser("fetch-v2", help="download the 145M v2 ratings and films parquets")
    fv2.add_argument("--dataset", default="titouann/letterboxd-140M-movies-ratings-2026")
    fv2.add_argument("--raw", default="data/raw/lb145m")
    fv2.set_defaults(func=cmd_fetch_v2)

    iv2 = sub.add_parser("inspect-v2", help="validate and summarize the v2 parquet files")
    iv2.add_argument("--raw", default="data/raw/lb145m")
    iv2.set_defaults(func=cmd_inspect_v2)

    v2 = sub.add_parser("v2", help="build a data-v2 artifact from the 145M dataset")
    v2.add_argument("--raw", default="data/raw/lb145m")
    v2.add_argument("--outdir", required=True)
    v2.add_argument("--dim", type=int, default=64)
    v2.add_argument("--min-ratings", type=int, default=3)
    v2.add_argument("--sample-users", type=int, default=None)
    v2.add_argument("--max-ratings", type=int, default=None)
    v2.add_argument("--seed", type=int, default=42)
    v2.set_defaults(func=cmd_v2)

    fi = sub.add_parser(
        "foldin", help="fold recent TMDB releases into delta.parquet without retraining SVD"
    )
    fi.add_argument("--base", default="data/artifacts/v2")
    fi.add_argument("--out", default=None, help="output parquet (default: <base>/delta.parquet)")
    fi.add_argument("--existing", default=None, help="prior delta.parquet to preserve and extend")
    fi.add_argument("--since", default=None, help="YYYY-MM-DD lower release bound")
    fi.add_argument("--until", default=None, help="YYYY-MM-DD upper release bound")
    fi.add_argument("--days", type=int, default=120, help="lookback window when --since is omitted")
    fi.add_argument("--min-votes", type=int, default=50)
    fi.add_argument("--max-films", type=int, default=500)
    fi.add_argument("--max-pages", type=int, default=25)
    fi.set_defaults(func=cmd_foldin)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
