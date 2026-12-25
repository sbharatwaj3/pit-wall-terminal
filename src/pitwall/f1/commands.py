"""`pitwall data | train | backtest | season | update`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..sim.loader import user_dir
from .bundle import NoData, open_store, train_all, write_snapshot
from .client import FetchError, JolpicaClient
from .game import GameError, League, load_season, save_season
from .store import FIRST_SEASON, Store, cache_dir, default_db, fetch_season, validate


def add_parsers(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    data = sub.add_parser("data", help="download, check or package the real F1 data")
    data.add_argument("action", choices=("fetch", "check", "snapshot"))
    data.add_argument("--seasons", default="", metavar="2010-2026", help="default: everything")
    data.add_argument("--offline", action="store_true", help="rebuild from the on-disk cache only")
    data.add_argument("--refresh", action="store_true", help="ask again even if cached")
    data.add_argument("--no-pits", action="store_true", help="skip pit stops (one request per race)")
    data.add_argument("--laps", action="store_true", help="also every lap time (thousands of requests, hours)")
    data.add_argument("--timing", action="store_true", help="also tyre stints and weather through FastF1")
    train = sub.add_parser("train", help="train and calibrate StrengthNet")
    train.add_argument("--output", type=Path, help="default: your Pit Wall folder")
    test = sub.add_parser("backtest", help="walk-forward backtest against the baselines")
    test.add_argument("--seasons", default="2022-2026")
    test.add_argument("--output", type=Path)
    season = sub.add_parser("season", help="open Season Sim, or project a season in the terminal")
    season.add_argument("--headless", action="store_true", help="print the projection instead of opening the game")
    season.add_argument("--year", type=int, help="a past season to replay (default: project the next one)")
    season.add_argument("--from-round", type=int, default=1)
    season.add_argument("--sims", type=int, default=10_000)
    season.add_argument("--seed", type=int, default=1)
    season.add_argument("--lineup", type=Path, help="JSON file with seats and calendar")
    season.add_argument("--write-lineup", type=Path, help="write that file, ready for editing, and stop")
    season.add_argument("--save", type=Path, help="continue from a season save file")
    season.add_argument("--export", type=Path, metavar="FOLDER", help="write CSV and HTML")
    update = sub.add_parser("update", help="pull the newest race and refresh the projection")
    update.add_argument("--sims", type=int, default=10_000)
    update.add_argument("--train", action="store_true", help="also retrain when a season has just ended")


def years(text: str, last: int) -> list[int]:
    if not text:
        return list(range(FIRST_SEASON, last + 1))
    lo, _, hi = text.partition("-")
    out = list(range(int(lo), int(hi or lo) + 1))
    if not out or out[0] < FIRST_SEASON:
        raise ValueError(f"seasons start at {FIRST_SEASON}")
    return out


def run(args: argparse.Namespace) -> int:
    """Dispatch; every expected failure becomes one line on stderr."""
    try:
        action = {"data": _data, "train": _train, "backtest": _backtest, "season": _season, "update": _update}
        return action[args.command](args)
    except BrokenPipeError:
        raise  # `| head` closed the pipe: the console entry point deals with it
    except (NoData, FetchError, GameError, ValueError, OSError) as exc:
        print(f"pitwall: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f'pitwall: {exc.name} is missing; install the extras with `pip install -e ".[ml]"`', file=sys.stderr)
        return 1


def _this_year() -> int:
    from datetime import date

    return date.today().year


def print_checks(store: Store) -> int:
    print("season races results quali sprint  pits   laps stints weather  points check")
    bad = 0
    for c in validate(store):
        bad += len(c.problems)
        print(
            f"{c.season:>6}{c.events:>6}{c.results:>8}{c.quali:>6}{c.sprints:>7}{c.pit_stops:>6}{c.laps:>7}{c.stints:>7}"
            f"{c.weather:>8}  {'ok' if not c.problems else f'{len(c.problems)} PROBLEMS'}"
        )
        for text in [*c.problems[:8], *c.notes[:4]]:
            print(f"         {text}")
    return bad


def _data(args: argparse.Namespace) -> int:
    if args.action == "check":
        with open_store() as store:
            return 1 if print_checks(store) else 0
    if args.action == "snapshot":
        with Store() as store:
            write_snapshot(store)
        return 0
    client = JolpicaClient(cache_dir(), offline=args.offline, log=print)
    with open_store() if default_db().is_file() else Store() as store:
        for season in years(args.seasons, _this_year()):
            fetch_season(store, client, season, not args.no_pits, args.laps, args.refresh, print)
        if args.timing:
            from .timing import fetch_timing

            fetch_timing(store, cache_dir().parent / "timing", args.offline, print)
        print(f"{client.requests} requests, database at {store.path}")
        return 1 if print_checks(store) else 0


def _train(args: argparse.Namespace) -> int:
    folder = args.output or user_dir() / "f1" / "trained"
    with open_store() as store:
        train_all(store, folder, default_db().parent / "models", print)
    print(f"models written to {folder}")
    return 0


def _backtest(args: argparse.Namespace) -> int:
    from .backtest import run as run_backtest
    from .report import report_data, text_report, write_backtest

    with open_store() as store:
        seasons = [y for y in years(args.seasons, 9999) if y in store.seasons()]
        if not seasons:
            raise ValueError("no completed season in that range")
        data = report_data(run_backtest(store, default_db().parent / "models", seasons, log=print))
    data = json.loads(json.dumps(data))
    print("\n" + text_report(data) + "\n")
    for path in write_backtest(data, args.output or user_dir() / "f1" / "trained"):
        print(f"wrote {path}")
    return 0


def print_projection(league: League, sims: int, export: Path | None) -> None:
    from .report import export_season

    odds = league.project(sims)
    g, names = league.game, league.names
    print(f"{g.season}, after {len(g.played)} of {len(g.calendar)} rounds, {sims:,} simulated seasons")
    title, expected = odds.title(), odds.expected()
    now = {s.id: s.points for s in league.standings()}
    team = dict(zip(odds.drivers, odds.driver_team, strict=True))
    print(f"{'':<24}{'':<18}{'now':>6}{'expected':>10}{'title':>8}")
    for d in sorted(expected, key=lambda d: -expected[d]):
        print(f"{names.driver(d):<24}{names.team(team[d]):<18}{now.get(d, 0):>6g}{expected[d]:>10.0f}{title[d]:>8.1%}")
    print("Constructors: " + ", ".join(
        f"{names.team(t)} {p:.0%}" for t, p in sorted(odds.team_title().items(), key=lambda kv: -kv[1])[:5]
    ))  # fmt: skip
    if export:
        for path in export_season(league, odds, export):
            print(f"wrote {path}")


def _season(args: argparse.Namespace) -> int:
    if not (args.headless or args.write_lineup or args.export):
        from ..ui.app import PitWallApp

        PitWallApp(start="season").run()
        return 0
    with open_store() as store:
        if args.save:
            league = League(store, load_season(args.save))
        elif args.year:
            league = League.replay(store, args.year, args.from_round, seed=args.seed)
        else:
            league = League.projection(store, seed=args.seed)
        if args.write_lineup:
            league.write_lineup(args.write_lineup)
            print(f"wrote {args.write_lineup}")
            return 0
        if args.lineup:
            league.apply_lineup(args.lineup)
        print_projection(league, args.sims, args.export)
    return 0


def _update(args: argparse.Namespace) -> int:
    """Refresh the season in progress and project the rest of it."""
    client = JolpicaClient(cache_dir(), log=print)
    with open_store() as store:
        before = store.seasons()[-1]
        for season in (before + 1, _this_year()):
            fetch_season(store, client, season, refresh=True, log=print)
        if args.train and store.seasons()[-1] > before:
            train_all(store, user_dir() / "f1" / "trained", default_db().parent / "models", print)
        league = League.projection(store, name="Live projection", seed=1)
        if args.sims:
            print_projection(league, args.sims, None)
        league.store_odds(league.project(args.sims or 1000))
        print(f"saved as {save_season(league.game)}")
    return 0


__all__ = ["add_parsers", "run"]
