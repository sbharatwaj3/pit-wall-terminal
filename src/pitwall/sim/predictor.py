"""Live strategy predictor: a vectorised Monte Carlo of the rest of the race.

``snapshot`` copies the handful of numbers needed out of a live race (call it on the UI
thread); ``predict`` then runs entirely on that copy and is safe in a worker thread.
Every array has shape (simulations, cars), so numpy does the heavy lifting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .engine import Race
from .models import Status
from .strategy import SC_PIT_FACTOR, TWO_COMPOUND_PENALTY, Plan, StrategyModel
from .track import N_SEGS
from .tyres import DRY, Compound, TyreSet, ideal_compound, stint_losses, water_loss

FloatArray = NDArray[np.float64]
STAY_OUT_LAPS = 5  # in the wet, "stay out" means: no stop for at least this long


@dataclass(slots=True)
class CarSnap:
    index: int
    behind: float  # seconds behind the leader (laps down converted to time)
    pace: float  # s/lap versus reference, tyres and fuel excluded
    noise: float
    tyre: TyreSet
    used: set[Compound]
    penalty: float
    ai_plan: list[tuple[int, Compound]]  # laps from now


@dataclass(slots=True)
class Snapshot:
    laps_left: int
    cars: list[CarSnap]
    retired: int
    model: StrategyModel
    water: list[float]  # expected line water for each remaining lap
    base_lap: float
    overtaking: float
    neutral: bool
    seed: int
    tyre_bias: dict[Compound, float] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class Forecast:
    label: str
    plan: Plan
    mean: float
    best: int  # 10th percentile finishing position
    worst: int  # 90th percentile
    win: float
    podium: float
    points: float
    histogram: tuple[float, ...]


def snapshot(race: Race, tyre_bias: dict[Compound, float] | None = None) -> Snapshot:
    """Copy the live state. Cheap (about a millisecond)."""
    gaps = {i: g for i, g, _ in race.gaps()}
    lead = race.cars[race.ranking()[0]]
    laps_left = race.config.laps - lead.lap
    points = race.weather.forecast(precise=race.precise_forecast)
    lap_min = race.track.base_lap / 60.0
    water: list[float] = []
    w = race.weather.mean_water()
    for lap in range(laps_left):
        p = points[min(len(points) - 1, int(lap * lap_min // 5))]
        rain = p.chance * p.intensity
        w = min(1.0, max(0.0, w + lap_min * 60 * (0.0055 * rain * (1.05 - w) - 0.0011 * (1 - min(1.0, 2 * rain)))))
        water.append(w)
    first_wet = next((lap for lap, level in enumerate(water) if level > 0.12), 999)
    cars = []
    for c in race.cars:
        if not c.active:
            continue
        laps_down = (lead.count - c.count) // N_SEGS
        tyre = TyreSet(c.tyre.compound, c.tyre.wear, c.tyre.temp, c.tyre.grain, c.tyre.laps)
        plan = []
        if race.is_ai(c.index):
            stops = [(max(0, lap - c.lap), comp) for lap, comp in race.strategists[c.index].plan]
            # nobody makes a routine stop when rain is about to force another one
            plan = [s for s in stops if s[0] < first_wet - 8]
        cars.append(
            CarSnap(
                index=c.index,
                behind=gaps[c.index] + laps_down * race.track.base_lap,
                pace=sum(c.static) + c.damage,
                noise=0.25 + c.noise * 0.8,
                tyre=tyre,
                used=set(c.used),
                penalty=sum(c.pending),
                ai_plan=plan,
            )
        )
    return Snapshot(
        laps_left=laps_left,
        cars=cars,
        retired=sum(c.status is Status.OUT for c in race.cars),
        model=race.model,
        water=water,
        base_lap=race.track.base_lap,
        overtaking=race.track.spec.overtaking,
        neutral=race.flag.value in ("sc", "vsc"),
        seed=race.config.seed ^ (race.leader_lap * 7919),
        tyre_bias=dict(tyre_bias or {}),
    )


def _lap_losses(
    snap: Snapshot, tyre: TyreSet, stops: list[tuple[int, Compound]], hold: int = 0
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Loss for each remaining lap plus a mask of the laps that begin with a stop.

    Weather-forced tyre changes are inserted greedily on top of the given plan, but not
    before lap ``hold``.
    """
    n = snap.laps_left
    losses = np.zeros(n)
    boxes = np.zeros(n, dtype=bool)
    model = snap.model
    pending = dict(stops)
    compound = tyre.compound
    age = 0
    if compound.is_dry:
        age = round(tyre.wear / model.wear_lap[compound])
    changed_at = -9
    for lap in range(n):
        w = snap.water[lap]
        new = pending.pop(lap, None)
        if new is None and lap >= hold and lap - changed_at > 2:
            ideal = ideal_compound(w)
            mismatch = ideal.is_dry != compound.is_dry or (not ideal.is_dry and ideal is not compound)
            if mismatch and water_loss(compound, w) - water_loss(ideal, w) > 5.0:
                new = ideal
                pending.clear()  # rain tears up the dry-weather plan
        if new is not None:
            compound, age, changed_at = new, 0, lap
            boxes[lap] = True
        if compound.is_dry:
            cum = model.cum[compound]
            k = min(age, len(cum) - 2)
            loss = float(cum[k + 1] - cum[k]) * (1.0 + snap.tyre_bias.get(compound, 0.0) * min(1.0, age / 10))
        else:
            loss = 0.045 * age
        losses[lap] = loss + water_loss(compound, w)
        age += 1
    return losses, boxes


def _simulate(
    snap: Snapshot, target: int, stops: list[tuple[int, Compound]], sims: int, hold: int = 0, extra: float = 0.0
) -> NDArray[np.int64]:
    """Finishing positions (one per simulation) of the target car."""
    n = snap.laps_left
    count = len(snap.cars)
    rng = np.random.default_rng(snap.seed)
    pace = np.empty((n, count))
    boxes = np.empty((n, count), dtype=bool)
    me = 0
    for i, car in enumerate(snap.cars):
        plan = stops if car.index == target else car.ai_plan
        if car.index == target:
            me = i
        losses, box = _lap_losses(snap, car.tyre, plan, hold if car.index == target else 0)
        pace[:, i] = losses + car.pace
        boxes[:, i] = box
    noise = np.array([c.noise for c in snap.cars])
    total = np.tile(np.array([c.behind for c in snap.cars]), (sims, 1))
    # judgement error on everybody's underlying pace, then random retirements for rivals
    wet = max(snap.water, default=0.0) > 0.1  # rain makes everybody harder to predict
    pace_error = rng.normal(0.0, 0.40 if wet else 0.15, (sims, count))
    out_lap = np.where(rng.random((sims, count)) < 0.0016 * n, rng.integers(0, max(n, 1), (sims, count)), n + 1)
    out_lap[:, me] = n + 1
    order = np.argsort(total, axis=1)
    pit = snap.model.pit_loss
    neutral = np.full(sims, 2 if snap.neutral else 0)
    threshold = 1.5 - 1.1 * snap.overtaking
    rows = np.arange(sims)[:, None]
    for lap in range(n):
        lap_loss = pace[lap] + pace_error
        step = lap_loss + rng.normal(0.0, 1.0, (sims, count)) * noise
        starts = (neutral == 0) & (rng.random(sims) < 0.011)
        neutral = np.where(starts, 4, np.maximum(0, neutral - 1))
        slow = neutral > 0
        cost = np.where(slow, pit * SC_PIT_FACTOR, pit)[:, None]
        step = np.where(slow[:, None], step * 0.2, step)
        total = total + step + boxes[lap] * cost
        total = np.where(out_lap == lap, 1e6, total)
        # traffic: walk down last lap's order and hold up anyone without the pace to pass
        t = total[rows, order]
        speed = lap_loss[rows, order]
        lunge = rng.random((sims, count))
        free = boxes[lap][order]
        for p in range(1, count):
            ahead, mine = t[:, p - 1], t[:, p]
            advantage = speed[:, p - 1] - speed[:, p]
            stuck = (mine < ahead + 0.4) & (advantage < threshold * (0.4 + 1.2 * lunge[:, p])) & ~free[:, p - 1]
            stuck &= ahead < 1e5
            t[:, p] = np.where(stuck, np.maximum(mine, ahead + 0.4), mine)
        if slow.any():  # the field bunches up behind the safety car
            srt = np.argsort(t, axis=1)
            ts = t[rows, srt]
            packed = ts[:, :1] + np.minimum(ts - ts[:, :1], np.arange(count) * 0.9)
            packed = np.where(ts > 1e5, ts, packed)
            unsorted = np.empty_like(t)
            unsorted[rows, srt] = packed
            t = np.where((neutral == 2)[:, None], unsorted, t)
        total[rows, order] = t
        order = np.argsort(total, axis=1)
    total = total + np.array([c.penalty for c in snap.cars])
    total[:, me] += extra
    return np.asarray((total < total[:, me : me + 1]).sum(axis=1) + 1, dtype=np.int64)


def candidate_plans(snap: Snapshot, target: int) -> list[tuple[str, Plan]]:
    """The strategies worth comparing for this car right now."""
    car = next(c for c in snap.cars if c.index == target)
    n = snap.laps_left
    model = snap.model
    wet_now = snap.water[0] if snap.water else 0.0
    soon = snap.water[min(2, n - 1)] if n else 0.0
    plans: list[tuple[str, Plan]] = [("Stay out", Plan((), 0.0))]
    if n < 2:
        return plans
    if max(snap.water) > 0.12:
        plans = [("Stay out", Plan((), 1.0))]  # non-zero cost marks "until the weather forces a stop"
    if max(wet_now, soon) > 0.10 or not car.tyre.compound.is_dry:
        want = ideal_compound(soon)
        if want.is_dry:
            want = model.best_plan(n, None, car.used).stops[0][1]
        plans.append(("Box now", Plan(((0, want),), 0.0)))
        plans.append(("Box in 2", Plan(((min(2, n - 1), want),), 0.0)))
        return plans
    factor = SC_PIT_FACTOR if snap.neutral else 1.0
    plans.append(("Box now", model.best_plan(n, None, car.used, max_stops=2, first_pit_factor=factor)))
    plans.append(("1 stop", model.best_plan(n, car.tyre, car.used, max_stops=1, min_stops=1)))
    if n >= 10:
        plans.append(("2 stops", model.best_plan(n, car.tyre, car.used, max_stops=2, min_stops=2)))
    return plans


def predict(snap: Snapshot, target: int, sims: int = 160) -> list[Forecast]:
    """Compare strategies for ``target``; best first. Empty if the car is out."""
    if snap.laps_left <= 0 or all(c.index != target for c in snap.cars):
        return []
    dry_race = max(snap.water, default=0.0) < 0.1
    car = next(c for c in snap.cars if c.index == target)
    out = []
    for label, plan in candidate_plans(snap, target):
        hold = STAY_OUT_LAPS if label == "Stay out" and not dry_race else 0
        compounds = {c for c in car.used if c.is_dry} | {c for _, c in plan.stops}
        illegal = len(compounds) < 2 and all(c.is_dry for c in car.used)
        extra = TWO_COMPOUND_PENALTY if snap.model.two_compounds and dry_race and illegal else 0.0
        pos = _simulate(snap, target, list(plan.stops), sims, hold, extra)
        total = len(snap.cars) + snap.retired
        hist = np.bincount(pos, minlength=total + 1)[1:] / sims
        out.append(
            Forecast(
                label=label,
                plan=plan,
                mean=float(pos.mean()),
                best=int(np.percentile(pos, 10)),
                worst=int(np.percentile(pos, 90)),
                win=float((pos == 1).mean()),
                podium=float((pos <= 3).mean()),
                points=float((pos <= 10).mean()),
                histogram=tuple(float(x) for x in hist),
            )
        )
    return sorted(out, key=lambda f: f.mean)


__all__ = ["DRY", "Forecast", "Snapshot", "candidate_plans", "predict", "snapshot", "stint_losses"]
