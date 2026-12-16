"""``plant``: generate PLANT worlds and inspect them."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from cabin.plant.card import card, to_markdown
from cabin.plant.config import with_overrides
from cabin.plant.world import World, generate
from cabin.plant.worlds import WORLDS, get_world, small


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="plant", description="PLANT: planted-signal worlds for portfolio-trade cost models."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("worlds", help="list the world presets")

    gen = commands.add_parser("generate", help="simulate a world, save it and write its card")
    gen.add_argument("world", help="preset name, e.g. W2")
    gen.add_argument("--out", type=Path, required=True, help="output directory")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--small", action="store_true", help="scaled-down world for smoke runs")
    gen.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="PATH=VALUE",
        help="override a config field, e.g. cost.noise_bps=3 (repeatable)",
    )

    show = commands.add_parser("card", help="write and print the card of a saved world")
    show.add_argument("path", type=Path)

    args = parser.parse_args(argv)
    if args.command == "worlds":
        for name, cfg in WORLDS.items():
            print(f"{name}  {cfg.description}")
        return 0

    if args.command == "generate":
        cfg = get_world(args.world)
        cfg = with_overrides(small(cfg) if args.small else cfg, args.overrides)
        world = generate(cfg, args.seed)
        world.save(args.out)
        path = args.out
    else:
        world, path = World.load(args.path), args.path

    summary = card(world)
    (path / "card.json").write_text(json.dumps(summary, indent=2))
    text = to_markdown(summary)
    (path / "card.md").write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
