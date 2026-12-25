"""Walk-forward backtest: every race is predicted by models that have only seen earlier races.

One model per season is trained on all seasons before it. During the season its *weights* stay
fixed while the features (form, ratings, points) move on race by race. Temperatures and
retirement calibration for season Y come from the same procedure applied to seasons before Y.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .calibrate import calibrate, finishing_order, fit_dynamics, fit_scale, replay_history
from .features import ALL_NUMERIC, RaceRows, build
from .net import FORMAT, StrengthNet
from .pl import log_likelihood, odds
from .seasonsim import Dynamics, blank, lineup, simulate
from .store import DriverInfo, Event, Store

Array = NDArray[np.float64]
FIRST_OOS = 2018  # walk-forward predictions start here; earlier seasons are only ever trained on
TEST = (2022, 2023, 2024, 2025, 2026)
TRAIN_FROM = 2010


@dataclass(slots=True)
class Scores:
    """Averages over the races of one model."""

    races: int
    winner_hit: float
    top3: float  # share of the real podium that was predicted
    spearman: float  # over classified finishers
    order_loss: float  # Plackett-Luce negative log-likelihood per finishing place
    win_logloss: float
    win_brier: float
    podium_logloss: float
    podium_brier: float


@dataclass(slots=True)
class RaceScore:
    season: int
    values: dict[str, float]


def _spearman(strength: Array, order: list[int]) -> float:
    predicted = np.argsort(np.argsort(-strength[order], kind="stable"), kind="stable").astype(float)
    actual = np.arange(len(order), dtype=float)
    return float(np.corrcoef(predicted, actual)[0, 1])


def score_race(strength: Array, dnf: Array, race: RaceRows) -> RaceScore:
    order = finishing_order(race)
    o = odds(strength, dnf, sims=4000, seed=race.event.id)
    won = np.zeros(len(strength))
    won[order[0]] = 1.0
    podium = np.zeros(len(strength))
    podium[order[:3]] = 1.0
    p = np.clip(o.podium, 0.002, 0.998)
    top = np.argsort(-strength, kind="stable")[:3]
    return RaceScore(
        race.event.season,
        {
            "winner_hit": float(np.argmax(strength) == order[0]),
            "top3": len(set(top.tolist()) & set(order[:3])) / 3.0,
            "spearman": _spearman(strength, order),
            "order_loss": -log_likelihood(strength, order) / len(order),
            "win_logloss": -float(np.log(max(o.win[order[0]], 1e-4))),
            "win_brier": float(((o.win - won) ** 2).sum()),
            "podium_logloss": -float((podium * np.log(p) + (1 - podium) * np.log(1 - p)).mean()),
            "podium_brier": float(((o.podium - podium) ** 2).mean()),
        },
    )


def summarise(scores: Sequence[RaceScore]) -> Scores:
    keys = scores[0].values
    return Scores(len(scores), **{k: float(np.mean([s.values[k] for s in scores])) for k in keys})


# -- training the walk-forward models --------------------------------------------------------------


def load_races(store: Store, last: int) -> tuple[list[Event], dict[str, DriverInfo], dict[bool, list[RaceRows]]]:
    events = [e for e in store.events(TRAIN_FROM, last) if e.done]
    info = store.drivers()
    return events, info, {g: build(events, info, g)[0] for g in (True, False)}


def _key(races: list[RaceRows], season: int, grid: bool) -> str:
    """Cache key covering the configuration, the feature code's output and the training rows."""
    from .train import Config

    h = hashlib.sha256(json.dumps([FORMAT, asdict(Config()), list(ALL_NUMERIC), season, grid]).encode())
    for r in races:
        h.update(r.matrix().tobytes())
    return h.hexdigest()[:16]


def _train_one(job: tuple[list[RaceRows], int, bool, str]) -> str:
    import torch

    from .train import train

    races, season, _grid, path = job
    torch.set_num_threads(1)
    train(races, seed=season).save(Path(path))
    return path


def walk_forward_models(
    rows: dict[bool, list[RaceRows]], seasons: Sequence[int], folder: Path, log: Callable[[str], None] = lambda _: None
) -> dict[tuple[int, bool], StrengthNet]:
    """Uncalibrated models for each season, trained only on the seasons before it."""
    paths: dict[tuple[int, bool], Path] = {}
    jobs = []
    folder.mkdir(parents=True, exist_ok=True)
    for grid in (True, False):
        for season in seasons:
            past = [r for r in rows[grid] if r.event.season < season]
            path = folder / f"wf_{season}_{'grid' if grid else 'pre'}_{_key(past, season, grid)}.npz"
            paths[season, grid] = path
            if not path.is_file():
                jobs.append((past, season, grid, str(path)))
    if jobs:
        log(f"training {len(jobs)} walk-forward models")
        with ProcessPoolExecutor(min(4, os.cpu_count() or 1), mp_context=get_context("spawn")) as pool:
            for path_text in pool.map(_train_one, jobs):
                log(f"  {Path(path_text).name}")
    return {k: StrengthNet.load(p) for k, p in paths.items()}


# -- baselines ----------------------------------------------------------------------------------------


def _column(name: str) -> int:
    return ALL_NUMERIC.index(name)


def baseline_strengths(
    rows: list[RaceRows], events: list[Event], grid: bool, pool_seasons: Sequence[int]
) -> dict[str, dict[int, Array]]:
    """Raw strengths per event for each baseline."""
    out: dict[str, dict[int, Array]] = {"Previous race": {}, "Driver Elo": {}, "Driver + team Elo": {}}
    if grid:
        out["Grid order"] = {}
    last_place: dict[str, float] = {}
    by_id = {r.event.id: r for r in rows}
    for e in events:
        race = by_id[e.id]
        if e.season >= min(pool_seasons):
            x = race.matrix()
            if grid:
                out["Grid order"][e.id] = -np.log(1.0 + x[:, _column("grid")] * (len(x) - 1))
            out["Driver Elo"][e.id] = x[:, _column("d_elo")]
            out["Driver + team Elo"][e.id] = x[:, _column("d_elo")] + x[:, _column("t_elo")]
            middle = 0.6
            out["Previous race"][e.id] = -np.array([last_place.get(r.driver, middle) for r in race.rows])
        n = max(len(e.entrants) - 1, 1)
        last_place = {x_.driver: ((x_.position or n) - 1) / n for x_ in e.entrants}
    boosted = _boosted(rows, pool_seasons)
    if boosted:
        out["Gradient boosting"] = boosted
    return out


def _boosted(rows: list[RaceRows], seasons: Sequence[int]) -> dict[int, Array]:
    """LightGBM on the same features, predicting scaled finishing position. Empty if it is not installed."""
    try:
        import lightgbm as lgb
    except ImportError:
        return {}
    params: dict[str, Any] = {
        "objective": "l2", "learning_rate": 0.03, "num_leaves": 7, "min_data_in_leaf": 40, "feature_fraction": 0.4,
        "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1, "seed": 0, "num_threads": 4,
        "deterministic": True,
    }  # fmt: skip
    out: dict[int, Array] = {}
    for season in seasons:
        x, y, w = [], [], []
        for r in rows:
            if r.event.season >= season:
                break
            for row, e in zip(r.rows, r.entrants, strict=True):
                if e.classified is not None:
                    x.append(row.x)
                    y.append(-e.classified / len(r.rows))
                    w.append(0.5 ** ((season - 1 - r.event.season) / 4.0))
        booster = lgb.train(params, lgb.Dataset(np.array(x), np.array(y), weight=np.array(w)), num_boost_round=150)
        for r in rows:
            if r.event.season == season:
                out[r.event.id] = np.asarray(booster.predict(r.matrix()), dtype=float)
    return out


# -- the whole exam -------------------------------------------------------------------------------------


@dataclass(slots=True)
class SeasonLevel:
    season: int
    drivers: float  # Spearman, pre-season expected points against the real table
    teams: float
    drivers_last_year: float  # the same for "last year's table again"
    teams_last_year: float
    champion_probability: float
    team_champion_probability: float
    favourite: str
    champion: str


@dataclass(slots=True)
class Backtest:
    seasons: tuple[int, ...]
    race_day: dict[str, Scores]
    pre_weekend: dict[str, Scores]
    by_season: dict[int, dict[str, Scores]]  # race-day mode
    significance: dict[str, tuple[float, float, float]]  # "metric vs baseline" -> mean gain, 95% interval
    dnf_logloss: float
    dnf_logloss_base: float
    calibration: dict[str, list[tuple[float, float, int]]]  # predicted, observed, count
    season_level: list[SeasonLevel]


def reliability(p: Array, y: Array, edges: Sequence[float]) -> list[tuple[float, float, int]]:
    out = []
    for lo, hi in itertools.pairwise(edges):
        inside = (p >= lo) & (p < hi)
        if inside.sum() >= 5:
            out.append((float(p[inside].mean()), float(y[inside].mean()), int(inside.sum())))
    return out


def _bootstrap(gain: Array, rng: np.random.Generator) -> tuple[float, float, float]:
    means = gain[rng.integers(0, len(gain), (4000, len(gain)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(gain.mean()), float(lo), float(hi)


def _rank_correlation(predicted: dict[str, float], actual: list[str]) -> float:
    names = [a for a in actual if a in predicted]
    order = sorted(names, key=lambda n: -predicted[n])
    a = np.array([order.index(n) for n in names], dtype=float)
    return float(np.corrcoef(a, np.arange(len(names), dtype=float))[0, 1])


def calibrated_models(
    raw: dict[tuple[int, bool], StrengthNet], rows: dict[bool, list[RaceRows]], seasons: Sequence[int]
) -> dict[tuple[int, bool], StrengthNet]:
    """Calibrate each season's model on the out-of-sample predictions of all earlier seasons."""
    out = {}
    for grid in (True, False):
        pairs: list[tuple[Array, Array, Array]] = []
        past: list[RaceRows] = []
        for season in sorted({s for s, g in raw if g == grid}):
            model = raw[season, grid]
            if season in seasons:
                out[season, grid] = calibrate(model, pairs, past)
            for r in rows[grid]:
                if r.event.season == season:
                    pairs.append(model.raw(r))
                    past.append(r)
    return out


def run(
    store: Store,
    folder: Path,
    seasons: Sequence[int] = TEST,
    sims: int = 4000,
    log: Callable[[str], None] = lambda _: None,
) -> Backtest:
    """Run everything. Trained models are cached in ``folder``."""
    events, info, rows = load_races(store, max(seasons))
    pool = range(FIRST_OOS, max(seasons) + 1)
    raw = walk_forward_models(rows, pool, folder, log)
    models = calibrated_models(raw, rows, seasons)
    rng = np.random.default_rng(0)
    tables: dict[bool, dict[str, Scores]] = {}
    per_race: dict[bool, dict[str, list[RaceScore]]] = {}
    dnf_p: list[float] = []
    dnf_base: list[float] = []
    dnf_y: list[float] = []
    points: dict[str, list[tuple[float, float]]] = {"win": [], "podium": []}
    for grid in (True, False):
        log(f"scoring {'race-day' if grid else 'pre-weekend'} predictions")
        test = [r for r in rows[grid] if r.event.season in seasons]
        base = baseline_strengths(rows[grid], events, grid, list(pool))
        results: dict[str, list[RaceScore]] = {"StrengthNet": [], **{k: [] for k in base}}
        rate = {
            s: float(np.mean([e.retired for r in rows[grid] if s - 4 <= r.event.season < s for e in r.entrants]))
            for s in seasons
        }
        temperature = {}
        for name, strengths in base.items():
            for s in seasons:
                past = [r for r in rows[grid] if FIRST_OOS <= r.event.season < s]
                temperature[name, s] = fit_scale(
                    [strengths[r.event.id] for r in past], [finishing_order(r) for r in past]
                )[0]
        for r in test:
            season = r.event.season
            pred = models[season, grid].predict(r)
            results["StrengthNet"].append(score_race(pred.strength, pred.dnf, r))
            flat = np.full(len(r.rows), rate[season])
            for name, strengths in base.items():
                results[name].append(score_race(strengths[r.event.id] / temperature[name, season], flat, r))
            if grid:
                o = odds(pred.strength, pred.dnf, 4000, r.event.id)
                for i, e in enumerate(r.entrants):
                    points["win"].append((float(o.win[i]), float(e.classified == 1)))
                    points["podium"].append((float(o.podium[i]), float(e.classified is not None and e.classified <= 3)))
                    if e.outcome in ("finished", "retired"):
                        dnf_p.append(float(pred.dnf[i]))
                        dnf_base.append(rate[season])
                        dnf_y.append(float(e.retired))
        per_race[grid] = results
        tables[grid] = {k: summarise(v) for k, v in results.items()}
    significance = {}
    for rival, grid in (
        ("Grid order", True),
        ("Driver + team Elo", True),
        ("Driver + team Elo", False),
        ("Gradient boosting", True),
    ):
        if rival not in per_race[grid]:
            continue
        for metric in ("order_loss", "win_logloss", "spearman"):
            ours = np.array([s.values[metric] for s in per_race[grid]["StrengthNet"]])
            theirs = np.array([s.values[metric] for s in per_race[grid][rival]])
            gain = ours - theirs if metric == "spearman" else theirs - ours
            mode = "race day" if grid else "pre-weekend"
            significance[f"{metric} vs {rival} ({mode})"] = _bootstrap(gain, rng)
    p, b, y = np.array(dnf_p), np.array(dnf_base), np.array(dnf_y)
    ll = lambda q: float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean())
    curves = {}
    for name, edges in (
        ("win", (0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.01)),
        ("podium", (0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85, 1.01)),
    ):
        arr = np.array(points[name])
        curves[name] = reliability(arr[:, 0], arr[:, 1], edges)
    curves["dnf"] = reliability(p, y, (0, 0.06, 0.08, 0.10, 0.12, 0.15, 0.2, 0.3, 1.01))
    by_season = {s: {k: summarise([x for x in v if x.season == s]) for k, v in per_race[True].items()} for s in seasons}
    level = [season_level(store, events, info, raw, models, s, sims) for s in seasons]
    return Backtest(
        tuple(seasons),
        tables[True],
        tables[False],
        by_season,
        significance,
        ll(np.clip(p, 0.01, 0.99)),
        ll(b),
        curves,
        level,
    )


def dynamics_before(
    events: list[Event], info: dict[str, DriverInfo], raw: dict[tuple[int, bool], StrengthNet], season: int
) -> Dynamics:
    """In-season drift measured on the walk-forward seasons before ``season``."""
    years = sorted({s for s, g in raw if not g and s < season})
    return fit_dynamics(
        [[e for e in events if e.season == y] for y in years],
        lambda y: raw[y, False],
        lambda y: replay_history(events, info, y),
    )


def season_level(
    store: Store,
    events: list[Event],
    info: dict[str, DriverInfo],
    raw: dict[tuple[int, bool], StrengthNet],
    models: dict[tuple[int, bool], StrengthNet],
    season: int,
    sims: int,
) -> SeasonLevel:
    """Project a whole season from the day before round 1 and compare with what happened."""
    year = [e for e in events if e.season == season]
    first = lineup(year[0])  # later line-up changes are not known in March
    odds_ = simulate(
        models[season, False],
        replay_history(events, info, season),
        [blank(e, first) for e in year],
        sims=sims,
        seed=season,
        dynamics=dynamics_before(events, info, raw, season),
    )
    drivers = [d for d, _, _ in store.standings(season, "drivers")]
    teams = [t for t, _, _ in store.standings(season, "constructors")]
    lineages = {t: v[1] for t, v in store.teams().items()}
    before = {d: p for d, p, _ in store.standings(season - 1, "drivers")}
    before_team = {lineages[t]: p for t, p, _ in store.standings(season - 1, "constructors")}
    title = odds_.title()
    favourite = max(title, key=lambda d: title[d])
    return SeasonLevel(
        season,
        _rank_correlation(odds_.expected(), drivers),
        _rank_correlation(odds_.team_expected(), teams),
        _rank_correlation({d: before.get(d, -1.0) for d in odds_.expected()}, drivers),
        _rank_correlation({t: before_team.get(lineages[t], -1.0) for t in teams}, teams),
        title.get(drivers[0], 0.0),
        odds_.team_title().get(teams[0], 0.0),
        favourite,
        drivers[0],
    )
