"""Command line entry point: the game itself plus a few headless tools."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pitwall", description="Terminal motorsport strategy game")
    parser.add_argument("--version", action="version", version=f"pitwall {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="command")
    sim = sub.add_parser("sim", help="simulate one race without the interface and print the result")
    sim.add_argument("--track", default="meridian_park")
    sim.add_argument("--seed", type=int, default=1)
    sim.add_argument("--laps", type=int, help="default: full distance")
    sim.add_argument("--weather", default="random")
    sim.add_argument("--export", type=Path, metavar="FOLDER", help="also write CSV and HTML files here")
    gen = sub.add_parser("generate-track", help="print a freshly generated circuit as TOML")
    gen.add_argument("--seed", type=int, default=1)
    gen.add_argument("--style")
    sub.add_parser("check", help="validate your custom tracks and grid")
    from .f1.commands import add_parsers

    add_parsers(sub)
    return parser


def _sim(args: argparse.Namespace) -> int:
    from .sim.engine import Race
    from .sim.loader import load_grid, track_specs
    from .sim.models import RaceConfig, default_entries, fmt_time
    from .sim.weather import PRESETS

    specs = track_specs()
    if args.track not in specs:
        print(f"unknown track; choose from: {', '.join(specs)}", file=sys.stderr)
        return 2
    if args.weather not in PRESETS:
        print(f"unknown weather; choose from: {', '.join(PRESETS)}", file=sys.stderr)
        return 2
    spec = specs[args.track]
    laps = args.laps or spec.laps
    if laps < 3:
        print("a race needs at least 3 laps", file=sys.stderr)
        return 2
    config = RaceConfig(
        track=spec,
        entries=default_entries(load_grid()),
        seed=args.seed,
        laps=laps,
        weather=args.weather,
        title="Headless",
    )
    race = Race(config).run()
    print(f"{spec.name}, {laps} laps, seed {args.seed}")
    for r in race.classification():
        gap = r.gap if r.status == "Finished" else f"OUT ({r.status})"
        print(f"{r.position:>2} {r.code} {r.team:<24}{gap:<20}{fmt_time(r.best_lap):>10} {r.stops} stops")
    if args.export:
        from .stats.export import export_race

        for path in export_race(race, args.export):
            print(f"wrote {path}")
    return 0


def _generate(args: argparse.Namespace) -> int:
    from .sim.trackgen import GenerationError, generate_track, to_toml

    try:
        print(to_toml(generate_track(args.seed, args.style).spec))
    except GenerationError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def _check() -> int:
    from .sim.loader import DataError, build_track, parse_grid, parse_track, user_dir
    from .sim.trackgen import problems

    folder = user_dir()
    bad = 0
    paths = sorted((folder / "tracks").glob("*.toml"))
    for path in paths:
        try:
            issues = problems(build_track(parse_track(path)))
        except DataError as exc:
            issues = [str(exc)]
        bad += bool(issues)
        print(f"{path.name}: {'; '.join(issues) if issues else 'ok'}")
    grid = folder / "grid.toml"
    if grid.is_file():
        try:
            parse_grid(grid)
            print("grid.toml: ok")
        except DataError as exc:
            bad += 1
            print(f"grid.toml: {exc}")
    if not paths and not grid.is_file():
        print(f"nothing to check in {folder}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "sim":
        return _sim(args)
    if args.command == "generate-track":
        return _generate(args)
    if args.command == "check":
        return _check()
    if args.command:
        from .f1.commands import run as run_f1

        return run_f1(args)
    from .ui.app import PitWallApp

    PitWallApp().run()
    return 0


def run() -> int:
    """Console entry point; survives `pitwall sim | head`."""
    try:
        return main()
    except BrokenPipeError:
        sys.stderr.close()
        return 0


if __name__ == "__main__":
    sys.exit(run())
