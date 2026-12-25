"""Strategy maths and the AI strategists.

``StrategyModel`` tabulates how much time each compound loses over a stint. Planning a race
is then a small search over stop laps and compounds, cheap enough to redo at any moment.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from . import fuel as fuel_model
from .fuel import EngineMode, FuelMode
from .models import Car, Flag, Instruction
from .specs import TrackSpec
from .tyres import DRY, SPECS, Compound, TyreSet, ideal_compound, stint_losses, water_loss

if TYPE_CHECKING:
    from .engine import Race

TWO_COMPOUND_PENALTY = 30.0
SC_PIT_FACTOR = 0.50  # share of the normal pit loss paid under a safety car
VSC_PIT_FACTOR = 0.68


@dataclass(slots=True, frozen=True)
class Plan:
    """Stops as (laps from now, compound); cost is relative seconds to the flag."""

    stops: tuple[tuple[int, Compound], ...]
    cost: float

    def describe(self) -> str:
        if not self.stops:
            return "5+ laps, then as weather needs" if self.cost == 1.0 else "run to the end"
        return " + ".join(f"{SPECS[c].letter} in {n}" if n else f"{SPECS[c].letter} now" for n, c in self.stops)


class StrategyModel:
    """Per-race table of cumulative tyre losses."""

    def __init__(
        self, spec: TrackSpec, track_temp: float, laps: int, management: float = 1.0, two_compounds: bool = True
    ) -> None:
        self.two_compounds = two_compounds  # does the two-dry-compounds rule apply?
        self.spec = spec
        self.laps = laps
        self.pit_loss = spec.pit_loss_s
        self.position_cost = 1.5 + 5.0 * (1.0 - spec.overtaking)  # stops hurt more where nobody can pass
        self.cum: dict[Compound, NDArray[np.float64]] = {}
        self.wear_lap: dict[Compound, float] = {}
        size = 2 * laps + 12
        for c in DRY:
            losses = stint_losses(c, size, spec.length_km, spec.abrasion, track_temp, management)
            self.cum[c] = np.concatenate([[0.0], np.cumsum(losses)])
            self.wear_lap[c] = spec.length_km / SPECS[c].life_km * spec.abrasion * management

    def used_curve(self, tyre: TyreSet, n: int) -> NDArray[np.float64]:
        """Cumulative loss of running the current set for 0..n more laps."""
        if not tyre.compound.is_dry:
            # on a dry road treaded tyres are hopeless; price them accordingly
            return np.arange(n + 1, dtype=np.float64) * water_loss(tyre.compound, 0.0)
        cum = self.cum[tyre.compound]
        age = min(round(tyre.wear / self.wear_lap[tyre.compound]), len(cum) - n - 1)
        age = max(0, age)
        curve = cum[age : age + n + 1] - cum[age]
        return np.asarray(curve)

    def best_plan(
        self,
        n: int,
        tyre: TyreSet | None,
        used: set[Compound],
        max_stops: int = 2,
        min_stops: int = 0,
        first_pit_factor: float = 1.0,
        stop_now: bool = False,
        rng: random.Random | None = None,
        fuzz: float = 0.0,
    ) -> Plan:
        """Cheapest plan for ``n`` remaining laps.

        ``tyre=None`` or ``stop_now`` means the first stop happens immediately, costing
        ``first_pit_factor`` of a normal stop. ``fuzz`` adds seconds of judgement error.
        """

        def err() -> float:
            return rng.gauss(0.0, fuzz) if rng is not None and fuzz else 0.0

        def rule(*extra: Compound) -> float:
            if not self.two_compounds:
                return 0.0
            total = {c for c in used if c.is_dry} | set(extra)
            wet_used = any(not c.is_dry for c in used)
            return 0.0 if len(total) >= 2 or wet_used else TWO_COMPOUND_PENALTY

        pit = self.pit_loss + self.position_cost
        options: list[Plan] = []
        if n <= 0:
            return Plan((), 0.0)
        now = stop_now or tyre is None
        cur = np.zeros(1) if now or tyre is None else self.used_curve(tyre, n)
        first = pit * first_pit_factor if now else pit
        if not now and min_stops == 0:
            options.append(Plan((), float(cur[n]) + rule() + err()))
        if max_stops >= 1 and min_stops <= 1:
            for c in DRY:
                cum = self.cum[c]
                if now:
                    options.append(Plan(((0, c),), float(cum[n]) + first + rule(c) + err()))
                else:
                    i = np.arange(1, n) if n > 1 else np.array([0])
                    total = cur[i] + cum[n - i]
                    k = int(np.argmin(total))
                    options.append(Plan(((int(i[k]), c),), float(total[k]) + pit + rule(c) + err()))
        if max_stops >= 2 and n >= 8:
            for a, b in product(DRY, DRY):
                ca, cb = self.cum[a], self.cum[b]
                if now:
                    j = np.arange(3, n - 2)
                    total = ca[j] + cb[n - j]
                    k = int(np.argmin(total))
                    options.append(Plan(((0, a), (int(j[k]), b)), float(total[k]) + first + pit + rule(a, b) + err()))
                else:
                    grid_i, grid_j = _pairs(n)
                    total = cur[grid_i] + ca[grid_j] + cb[n - grid_i - grid_j]
                    k = int(np.argmin(total))
                    i0, j0 = int(grid_i[k]), int(grid_j[k])
                    options.append(Plan(((i0, a), (i0 + j0, b)), float(total[k]) + 2 * pit + rule(a, b) + err()))
        if not options:  # too short for the requested number of stops
            return self.best_plan(n, tyre, used, max_stops, 0, first_pit_factor, stop_now, rng, fuzz)
        return min(options, key=lambda p: p.cost)

    def start_plan(self, laps: int, rng: random.Random | None = None, fuzz: float = 0.0) -> tuple[Compound, Plan]:
        """Pick a starting compound together with the plan it belongs to."""
        best: tuple[Compound, Plan] | None = None
        for c in DRY:
            plan = self.best_plan(laps, TyreSet(c), {c}, rng=rng, fuzz=fuzz)
            if best is None or plan.cost < best[1].cost:
                best = (c, plan)
        assert best is not None
        return best


_PAIR_CACHE: dict[int, tuple[NDArray[np.int64], NDArray[np.int64]]] = {}


def _pairs(n: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """All (first stop lap, second stint length) pairs with sensible stint lengths."""
    if n not in _PAIR_CACHE:
        i, j = np.meshgrid(np.arange(1, n), np.arange(3, n), indexing="ij")
        keep = i + j <= n - 3
        _PAIR_CACHE[n] = (i[keep], j[keep])
    return _PAIR_CACHE[n]


@dataclass(slots=True)
class Strategist:
    """AI pit wall for one car. All randomness comes from its own seeded stream."""

    car: int
    skill: float
    rng: random.Random
    plan: list[tuple[int, Compound]] = field(default_factory=list)  # absolute lap (completed laps at the stop)
    planned: bool = False
    nerve: float = 0.0  # personal bias when judging the weather
    neutral_seen: bool = False
    next_replan: int = 0

    def __post_init__(self) -> None:
        self.nerve = self.rng.gauss(0.0, 0.55 * (1.15 - self.skill))

    @property
    def fuzz(self) -> float:
        return 1.5 + 7.0 * (1.0 - self.skill)

    # -- planning -----------------------------------------------------------------------
    def choose_start(self, race: Race) -> Compound:
        water = race.weather.mean_water()
        if water > 0.12:
            return Compound.WET if water > 0.58 else Compound.INTER
        compound, plan = race.model.start_plan(race.config.laps, self.rng, self.fuzz)
        self._adopt(plan, 0)
        return compound

    def _adopt(self, plan: Plan, lap: int) -> None:
        self.plan = [(lap + n, c) for n, c in plan.stops]
        self.planned = True

    def replan(self, race: Race, car: Car) -> None:
        n = race.config.laps - car.lap
        self._adopt(race.model.best_plan(n, car.tyre, car.used, rng=self.rng, fuzz=self.fuzz), car.lap)
        self.next_replan = car.lap + 10

    # -- decisions ----------------------------------------------------------------------
    def call(self, race: Race, car: Car, now: float) -> Compound | None:
        """Asked shortly before the pit entry: box this lap, and for what?"""
        choice = self._decide(race, car, now)
        if choice is not None:
            self.planned = False  # whatever was planned, the next stint needs fresh thinking
        return choice

    def _decide(self, race: Race, car: Car, now: float) -> Compound | None:
        done = car.lap + 1  # laps completed when the car reaches its box
        n = race.config.laps - done
        if n <= 0:
            return None
        weather_call = self._weather_call(race, car, n)
        if weather_call is not None:
            return weather_call
        if not car.tyre.compound.is_dry or race.weather.mean_water() > 0.10:
            return None
        if not self.planned or car.lap >= self.next_replan:
            self.replan(race, car)
        if race.flag in (Flag.SC, Flag.VSC):
            if not self.neutral_seen:
                self.neutral_seen = True
                return self._neutral_call(race, car, n)
        else:
            self.neutral_seen = False
        if car.damage > 0.5 and n > 3:
            return self._best_now(race, car, n)
        if car.tyre.wear > 0.95 and n > 2:
            stay = race.model.best_plan(n, car.tyre, car.used)
            go = race.model.best_plan(n, None, car.used)
            if go.cost < stay.cost + 1.0:
                return go.stops[0][1]
        if not self.plan:
            return None
        lap, compound = self.plan[0]
        if done >= lap:
            return self._best_now(race, car, n)
        if race.flag is Flag.GREEN and lap - done <= 3 and self._tactical(race, car, now, lap - done):
            return compound
        return None

    def _best_now(self, race: Race, car: Car, n: int, factor: float = 1.0) -> Compound:
        plan = race.model.best_plan(n, None, car.used, first_pit_factor=factor, rng=self.rng, fuzz=self.fuzz * 0.4)
        return plan.stops[0][1]

    def _weather_call(self, race: Race, car: Car, n: int) -> Compound | None:
        weather = race.weather
        water = weather.mean_water()
        if water < 0.02 and car.tyre.compound.is_dry and not weather.raining():
            return None
        rain = sum(weather.rain(weather.now, s) for s in range(3)) / 3.0
        lap_s = race.track.base_lap
        trend = 0.0050 * rain * (1.05 - water) - (0.0012 if rain < 0.05 else 0.0003)
        # sharper strategists look further ahead; everyone misjudges it a little
        ahead = min(1.0, max(0.0, water + trend * lap_s * (0.6 + 1.6 * self.skill)))
        ahead = min(1.0, max(0.0, ahead * (1.0 + 0.25 * self.nerve)))
        want = ideal_compound(ahead)
        if want.is_dry == car.tyre.compound.is_dry and (want.is_dry or want is car.tyre.compound):
            return None
        gain = water_loss(car.tyre.compound, ahead) - water_loss(want, ahead)
        factor = SC_PIT_FACTOR if race.flag is Flag.SC else 1.0
        payback = min(n, 6 + 6 * self.skill)
        if gain * payback < race.model.pit_loss * factor * (1.0 + 0.3 * self.nerve):
            return None
        return self._best_now(race, car, n) if want.is_dry else want

    def _neutral_call(self, race: Race, car: Car, n: int) -> Compound | None:
        factor = SC_PIT_FACTOR if race.flag is Flag.SC else VSC_PIT_FACTOR
        stay = race.model.best_plan(n, car.tyre, car.used)
        go = race.model.best_plan(n, None, car.used, first_pit_factor=factor)
        if go.cost + self.rng.gauss(0.0, self.fuzz) < stay.cost and car.tyre.laps > 3:
            return go.stops[0][1]
        return None

    def _tactical(self, race: Race, car: Car, now: float, early_by: int) -> bool:
        """Undercut the car ahead, or cover a rival who has just stopped."""
        ahead, _ = race.neighbours(car.index)
        eagerness = self.skill * (1.0 - early_by / 5.0)
        if ahead is not None and ahead.status.value == "running":
            gap = race.gap_between(ahead, car)
            if gap < 2.2 and ahead.tyre.compound.is_dry and self.rng.random() < 0.45 * eagerness:
                return True
        for rival in race.recent_stoppers(now, 1.3 * race.track.base_lap):
            was_close = 0.0 < rival.times[-1] - car.times[-1] < race.model.pit_loss + 4.0
            if rival.index != car.index and was_close and self.rng.random() < 0.35 * eagerness:
                return True
        return False

    def manage(self, race: Race, car: Car) -> None:
        """Once per lap: engine, fuel and driving instructions."""
        laps_left = race.config.laps - car.lap
        margin = (
            fuel_model.laps_of_fuel(car.fuel, race.track.spec.length_km, EngineMode.STANDARD, FuelMode.NORMAL)
            - laps_left
        )
        ahead, behind = race.neighbours(car.index)
        gap_ahead = race.gap_between(ahead, car) if ahead is not None else 99.0
        gap_behind = race.gap_between(car, behind) if behind is not None else 99.0
        fresh = car.tyre.laps < 3 and bool(car.stops)
        fight = gap_ahead < 1.5 or fresh
        if race.flag is not Flag.GREEN or (gap_ahead > 6.0 and gap_behind > 6.0):
            car.engine = EngineMode.CONSERVE if car.lap > 3 else EngineMode.STANDARD
        elif margin > -0.1 and (fight or laps_left <= 4) and self.rng.random() < 0.35 + 0.4 * self.skill:
            car.engine = EngineMode.PUSH
        else:
            car.engine = EngineMode.STANDARD
        if margin < (0.08 if laps_left < 10 else -0.15):
            car.fuel_mode = FuelMode.SAVE
        elif margin > 0.9 or (laps_left <= 5 and margin > 0.35):
            car.fuel_mode = FuelMode.RICH
        else:
            car.fuel_mode = FuelMode.NORMAL
        worn = car.tyre.wear > 0.75
        if fight and gap_ahead < 1.5 and not worn:
            car.instruction = Instruction.PUSH
        elif gap_behind < 1.0 and gap_ahead > 1.5:
            car.instruction = Instruction.DEFEND
        else:
            car.instruction = Instruction.NEUTRAL
