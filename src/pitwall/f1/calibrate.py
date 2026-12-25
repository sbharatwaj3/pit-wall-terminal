"""Calibration on out-of-sample predictions: temperature, retirement risk and season dynamics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from .features import History, RaceRows
from .net import StrengthNet, apply_scale
from .pl import log_likelihood
from .seasonsim import Dynamics, _expected_place, blank, lineup
from .store import DriverInfo, Event

Array = NDArray[np.float64]


def finishing_order(race: RaceRows) -> list[int]:
    """Row indices of classified cars, winner first."""
    ranked = [(e.classified, i) for i, e in enumerate(race.entrants) if e.classified is not None]
    return [i for _, i in sorted(ranked)]


def quali_order(race: RaceRows) -> list[int]:
    ranked = [(e.quali, i) for i, e in enumerate(race.entrants) if e.quali is not None]
    return [i for _, i in sorted(ranked)]


def win_loss(strength: Array, order: list[int]) -> float:
    """Negative log-probability of the first car in ``order`` under a softmax over the field."""
    s = strength - np.max(strength)
    return float(np.log(np.exp(s).sum()) - s[order[0]])


STRETCHES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def fit_scale(
    strengths: Sequence[Array], orders: Sequence[list[int]], stretches: Sequence[float] = (0.0,)
) -> tuple[float, float]:
    """(temperature, stretch) minimising order loss per place plus winner loss."""

    def cost(t: float, k: float) -> float:
        total = 0.0
        for raw, order in zip(strengths, orders, strict=True):
            s = apply_scale(raw, t, k)
            total += win_loss(s, order) - log_likelihood(s, order) / len(order)
        return total

    best = min(((float(t), k) for t in np.geomspace(0.02, 8.0, 50) for k in stretches), key=lambda a: cost(*a))
    fine = np.linspace(best[0] * 0.88, best[0] * 1.12, 25)
    return min(((float(t), best[1]) for t in fine), key=lambda a: cost(*a))


def fit_logistic(logits: Array, outcome: Array) -> tuple[float, float]:
    """Platt scaling by Newton's method, lightly pulled towards leaving the logits alone."""
    a, b = 1.0, 0.0
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-(a * logits + b)))
        w = p * (1 - p) + 1e-9
        g = np.array([((p - outcome) * logits).sum() + 5.0 * (a - 1.0), (p - outcome).sum()])
        cross = (w * logits).sum()
        h = np.array([[(w * logits**2).sum() + 5.0, cross], [cross, w.sum() + 1e-6]])
        step = np.linalg.solve(h, g)
        a, b = a - float(step[0]), b - float(step[1])
        if np.abs(step).max() < 1e-8:
            break
    return max(a, 0.0), b


def calibrate(model: StrengthNet, raw: Sequence[tuple[Array, Array, Array]], races: Sequence[RaceRows]) -> StrengthNet:
    """Set the calibration from out-of-sample (strength, retirement logit, qualifying) predictions."""
    model.temperature, model.stretch = fit_scale([s for s, _, _ in raw], [finishing_order(r) for r in races], STRETCHES)
    timed = [(q, order) for (_, _, q), r in zip(raw, races, strict=True) if (order := quali_order(r))]
    model.quali_temperature, model.quali_stretch = fit_scale([q for q, _ in timed], [o for _, o in timed], STRETCHES)
    x, y = [], []
    for (_, logit, _), race in zip(raw, races, strict=True):
        for z, e in zip(logit, race.entrants, strict=True):
            if e.outcome in ("finished", "retired"):
                x.append(z)
                y.append(float(e.retired))
    model.dnf_scale, model.dnf_shift = fit_logistic(np.array(x), np.array(y))
    return model


def fit_dynamics(
    seasons: Sequence[list[Event]], models: Callable[[int], StrengthNet], history_at: Callable[[int], History]
) -> Dynamics:
    """Measure how the model's opinion moves within past seasons.

    For each season the round-1 opinion is compared with the opinion before every later race.
    The spread at round 2 onwards gives the starting uncertainty and the drift per race; the
    link between a surprising result and the next change of opinion gives the momentum.
    """
    team_var: dict[int, list[float]] = defaultdict(list)
    driver_var: dict[int, list[float]] = defaultdict(list)
    xs: list[float] = []
    ys: list[float] = []
    for events in seasons:
        year = events[0].season
        model, live, frozen = models(year), history_at(year), history_at(year)
        last = events[-1].round
        previous: tuple[dict[str, float], dict[str, float]] | None = None
        for k, event in enumerate(events):
            empty = blank(event, lineup(event))
            race = live.rows(empty, False, last)
            now = model.predict(race).strength
            then = model.predict(frozen.rows(empty, False, last)).strength
            names = [r.driver for r in race.rows]
            change = dict(zip(names, now - then, strict=True))
            if previous is not None:
                before, surprise = previous
                for d, c in change.items():
                    if d in before and d in surprise:
                        xs.append(surprise[d])
                        ys.append(c - before[d])
            by_team: dict[str, list[float]] = defaultdict(list)
            for r in race.rows:
                by_team[r.lineage].append(change[r.driver])
            if k:
                means = np.array([np.mean(v) for v in by_team.values()])
                team_var[k].append(float(np.var(means)))
                driver_var[k].append(float(np.mean([np.var(v) for v in by_team.values() if len(v) == 2])))
            expected = _expected_place(now[None, :])[0]
            place = {e.driver: e.classified for e in event.entrants if e.classified is not None}
            size = max(len(names) - 1, 1)
            previous = (
                change,
                {d: (float(x) - place[d]) / size for d, x in zip(names, expected, strict=True) if d in place},
            )
            live.update(event)
    x, y = np.array(xs), np.array(ys)
    momentum = max(0.0, float((x * y).sum() / max((x * x).sum(), 1e-9)))
    reaction = momentum**2 * float(np.var(x)) if len(x) else 0.0

    def line(table: dict[int, list[float]]) -> tuple[float, float]:
        k = np.array([h for h, v in table.items() for _ in v], dtype=float)
        v = np.array([q for vs in table.values() for q in vs])
        slope, start = np.polyfit(k, v, 1)
        return max(float(start), 1e-4), max(float(slope), 1e-5)

    (t0, t1), (d0, d1) = line(team_var), line(driver_var)
    return Dynamics(
        start_team=float(np.sqrt(t0)),
        start_driver=float(np.sqrt(d0)),
        step_team=float(np.sqrt(max(t1 - 0.25 * reaction / 2, 1e-5))),
        step_driver=float(np.sqrt(max(d1 - 0.25 * reaction, 1e-5))),
        momentum=momentum,
    )


def replay_history(events: list[Event], info: dict[str, DriverInfo], season: int) -> History:
    """The world as it stood before round 1 of ``season``."""
    history = History(info)
    for e in events:
        if e.season >= season:
            break
        if e.done:
            history.update(e)
    history.begin_season(season)
    return history
