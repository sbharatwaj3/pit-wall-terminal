"""Where data and trained models live: shipped with the game, or refreshed by the user."""

from __future__ import annotations

import json
import lzma
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..settings import write_atomic
from ..sim.loader import DATA_DIR, user_dir
from .net import StrengthNet
from .seasonsim import Dynamics
from .store import Store, default_db

PACKAGED = DATA_DIR / "f1"
SNAPSHOT = PACKAGED / "history.sqlite3.xz"


class NoData(Exception):
    """Neither fetched data nor a shipped snapshot is available."""


def open_store() -> Store:
    """The fetched database, or a copy of the shipped snapshot on first use."""
    path = default_db()
    if not path.is_file():
        if not SNAPSHOT.is_file():
            raise NoData("no F1 data yet: run `pitwall data fetch`")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(lzma.decompress(SNAPSHOT.read_bytes()))
        tmp.replace(path)
    return Store(path)


def write_snapshot(store: Store, target: Path = SNAPSHOT) -> None:
    """Compress the database (without individual lap times) for shipping."""
    copy = sqlite3.connect(":memory:")
    store.conn.backup(copy)
    copy.execute("DELETE FROM laps")
    copy.commit()
    copy.execute("VACUUM")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(lzma.compress(copy.serialize(), preset=9))
    copy.close()


def model_dirs() -> list[Path]:
    """Freshly trained models win over the shipped ones."""
    return [user_dir() / "f1" / "trained", PACKAGED]


@dataclass(slots=True)
class ModelSet:
    """The pair of networks used for one season, plus how strengths drift within it."""

    race_day: StrengthNet
    pre_weekend: StrengthNet
    dynamics: Dynamics
    honest: bool  # False when the networks have seen the season they are asked about


def save_models(folder: Path, tag: str, race_day: StrengthNet, pre: StrengthNet, dynamics: Dynamics) -> None:
    race_day.save(folder / f"{tag}_grid.npz")
    pre.save(folder / f"{tag}_pre.npz")
    write_atomic(folder / f"{tag}.json", json.dumps(asdict(dynamics), indent=1))


def load_models(season: int, latest_data: int) -> ModelSet:
    """Networks trained only on seasons before ``season`` where they exist, else the final ones."""
    problem = "no trained model: run `pitwall train`"
    for folder in model_dirs():
        for tag in (f"before_{season}", "final"):
            path = folder / f"{tag}.json"
            if not path.is_file():
                continue
            try:
                dynamics = Dynamics(**json.loads(path.read_text(encoding="utf-8")))
                grid = StrengthNet.load(folder / f"{tag}_grid.npz")
                pre = StrengthNet.load(folder / f"{tag}_pre.npz")
            except (OSError, ValueError, TypeError, KeyError) as exc:
                problem = str(exc)
                continue
            return ModelSet(grid, pre, dynamics, tag != "final" or season > latest_data)
    raise NoData(problem)


def train_all(store: Store, folder: Path, cache: Path, log: Callable[[str], None] = lambda _: None) -> None:
    """Walk-forward models for past seasons and final models for the next one, all calibrated."""
    from .backtest import FIRST_OOS, calibrated_models, dynamics_before, load_races, walk_forward_models

    last = store.seasons()[-1]
    events, info, rows = load_races(store, last)
    if last < FIRST_OOS + 1:
        raise ValueError(f"training needs completed seasons up to at least {FIRST_OOS + 1}")
    raw = walk_forward_models(rows, range(FIRST_OOS, last + 2), cache, log)
    ready = calibrated_models(raw, rows, range(FIRST_OOS + 1, last + 2))
    for season in range(FIRST_OOS + 1, last + 2):
        log(f"season dynamics before {season}")
        dynamics = dynamics_before(events, info, raw, season)
        tag = "final" if season == last + 1 else f"before_{season}"
        save_models(folder, tag, ready[season, True], ready[season, False], dynamics)


# -- backtest report --------------------------------------------------------------------------------------


def report_path() -> Path | None:
    """The newest backtest report: the user's own, or the shipped one."""
    for folder in model_dirs():
        if (folder / "backtest.json").is_file():
            return folder / "backtest.json"
    return None


def load_report() -> dict[str, Any] | None:
    path = report_path()
    if path is None:
        return None
    try:
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data
    except (OSError, json.JSONDecodeError):
        return None
