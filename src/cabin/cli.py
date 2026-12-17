"""``cabin``: fit and evaluate models on PLANT worlds."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Deterministic cuBLAS; must be set before torch initialises CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from cabin.experiment import embeddings, grid, run, summarize
from cabin.models import MODELS
from cabin.plant.worlds import WORLDS
from cabin.verdicts import SEEDS, to_markdown, verdicts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cabin", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    one = commands.add_parser("run", help="fit and evaluate one model on one world")
    one.add_argument("world", choices=sorted(WORLDS))
    one.add_argument("model", choices=MODELS)
    one.add_argument("--seed", type=int, default=0, help="world seed")
    one.add_argument("--model-seed", type=int, default=0)
    _common(one)

    many = commands.add_parser("grid", help="run every (world, seed, model); resumes")
    many.add_argument("--worlds", nargs="+", default=sorted(WORLDS), choices=sorted(WORLDS))
    many.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    many.add_argument("--seeds", nargs="+", type=int, default=[0], help="world seeds")
    many.add_argument("--model-seeds", nargs="+", type=int, default=[0])
    _common(many)

    emb = commands.add_parser("embeddings", help="latent-cluster recovery of bond encodings")
    emb.add_argument("world", choices=sorted(WORLDS))
    emb.add_argument("--seeds", nargs="+", type=int, default=[0], help="world seeds")
    _common(emb)

    show = commands.add_parser("summary", help="print the results table of an output directory")
    show.add_argument("out", type=Path)

    judge = commands.add_parser("verdicts", help="check the pre-registered hypotheses")
    judge.add_argument("runs", type=Path, help="directory holding the study's outputs")
    judge.add_argument("--name", default="main", help="output name used by the study")
    judge.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))

    args = parser.parse_args(argv)
    kwargs = {}
    if args.command in ("run", "grid", "embeddings"):
        kwargs = {"smoke": args.small, "overrides": args.overrides, "device": args.device}
    if args.command == "run":
        record = run(
            args.world, args.seed, args.model, args.out, model_seed=args.model_seed, **kwargs
        )
        sys.stdout.write(f"within {record['effect']['within']:.3f}, written to {args.out}\n")
    elif args.command == "grid":
        grid(args.worlds, args.seeds, args.models, args.out, model_seeds=args.model_seeds, **kwargs)
        sys.stdout.write(summarize(args.out, args.models))
    elif args.command == "embeddings":
        for seed in args.seeds:
            record = embeddings(args.world, seed, args.out, **kwargs)
            for name, r in record.items():
                sys.stdout.write(
                    f"{args.world} s{seed} {name:22s} purity {r['purity']:.3f} "
                    f"(chance {r['chance']:.3f}) linear {r['linear']:.3f} dim {r['dim']}\n"
                )
    elif args.command == "verdicts":
        sys.stdout.write(to_markdown(verdicts(args.runs, args.name, tuple(args.seeds))))
    else:
        sys.stdout.write(summarize(args.out))
    return 0


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--small", action="store_true", help="scaled-down worlds for smoke runs")
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="override a world config field (repeatable)",
    )


if __name__ == "__main__":
    raise SystemExit(main())
