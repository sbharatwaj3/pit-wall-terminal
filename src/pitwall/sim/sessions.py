"""Practice and knockout qualifying: fast, seeded, lap-level simulations."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import StrEnum

from . import pace
from .models import Entry
from .specs import TrackSpec
from .track import Track
from .tyres import DRY, SPECS, Compound, water_loss
from .weather import make_weather


class Programme(StrEnum):
    """What a driver does with one practice run."""

    LONG_SOFT = "long_soft"
    LONG_MEDIUM = "long_medium"
    LONG_HARD = "long_hard"
    SETUP = "setup"
    QUALI_SIM = "quali_sim"

    @property
    def compound(self) -> Compound | None:
        return {
            Programme.LONG_SOFT: Compound.SOFT,
            Programme.LONG_MEDIUM: Compound.MEDIUM,
            Programme.LONG_HARD: Compound.HARD,
        }.get(self)


PRACTICE_RUNS = 3
MAX_SETUP_GAIN = 0.24


@dataclass(slots=True)
class PracticeResult:
    """What a team learned. Feeds the race predictor and the car setup."""

    knowledge: dict[Compound, float] = field(default_factory=lambda: dict.fromkeys(DRY, 0.0))  # 0-1
    measured_life: dict[Compound, float] = field(default_factory=dict)  # laps until the cliff
    measured_fade: dict[Compound, float] = field(default_factory=dict)  # s/lap lost per lap of age
    setup_gain: dict[str, float] = field(default_factory=dict)  # driver id -> s/lap
    quali_gain: dict[str, float] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)

    def tyre_bias(self, seed: int) -> dict[Compound, float]:
        """Residual error in the team's tyre model; more running means less error."""
        rng = random.Random(f"bias:{seed}")
        return {c: rng.gauss(0.0, 0.30) * (1.0 - 0.9 * self.knowledge[c]) for c in DRY}


def true_life(spec: TrackSpec, compound: Compound) -> float:
    """Laps to the performance cliff for an average driver."""
    return 0.80 * SPECS[compound].life_km / (spec.length_km * spec.abrasion)


def run_practice(track: Track, plan: dict[str, list[Programme]], entries: list[Entry], seed: int) -> PracticeResult:
    """Execute up to three programmes per driver (``plan`` is keyed by driver id)."""
    result = PracticeResult()
    by_id = {e.driver_id: e for e in entries}
    for driver_id, programmes in plan.items():
        entry = by_id[driver_id]
        rng = random.Random(f"practice:{seed}:{driver_id}")
        for programme in programmes[:PRACTICE_RUNS]:
            compound = programme.compound
            if compound is not None:
                quality = 0.42 + 0.0022 * entry.consistency
                known = result.knowledge[compound]
                result.knowledge[compound] = known + (1.0 - known) * quality
                spread = 0.16 * (1.0 - result.knowledge[compound])
                life = true_life(track.spec, compound) * (1.0 + rng.gauss(0.0, spread))
                result.measured_life[compound] = life
                result.measured_fade[compound] = 0.8 * SPECS[compound].fade / life
                result.log.append(f"{entry.code}: {compound.value} long run, about {life:.0f} laps before the cliff")
            elif programme is Programme.SETUP:
                old = result.setup_gain.get(driver_id, 0.0)
                gain = (MAX_SETUP_GAIN - old) * rng.uniform(0.35, 0.65)
                result.setup_gain[driver_id] = old + gain
                result.log.append(f"{entry.code}: setup work found {gain:.3f}s per lap")
            else:
                old = result.quali_gain.get(driver_id, 0.0)
                gain = (0.20 - old) * rng.uniform(0.4, 0.7)
                result.quali_gain[driver_id] = old + gain
                result.log.append(f"{entry.code}: low-fuel run, {gain:.3f}s in hand for qualifying")
    return result


class Release(StrEnum):
    EARLY = "early"  # clean road, little rubber
    MIDDLE = "middle"
    LATE = "late"  # most grip, most traffic


class Risk(StrEnum):
    BANKER = "banker"
    NORMAL = "normal"
    ALL_IN = "all_in"


@dataclass(slots=True, frozen=True)
class QualiCall:
    release: Release = Release.MIDDLE
    risk: Risk = Risk.NORMAL
    compound: Compound = Compound.SOFT


@dataclass(slots=True, frozen=True)
class QualiLap:
    entry: int
    time: float | None
    compound: Compound
    note: str = ""


KNOCKOUT = (15, 10)  # cars that survive rounds 1 and 2


class Qualifying:
    """Three-round knockout qualifying. Call ``run_round`` until ``finished``."""

    def __init__(
        self,
        track: Track,
        entries: list[Entry],
        seed: int,
        weather: str = "random",
        bonus: dict[str, float] | None = None,
        difficulty: float = 0.7,
    ) -> None:
        self.track = track
        self.entries = entries
        self.bonus = bonus or {}
        self.difficulty = difficulty
        self.rng = random.Random(f"quali:{seed}")
        climate = track.spec.climate
        self.weather = make_weather(
            random.Random(f"quali-weather:{seed}"),
            climate.air_temp,
            climate.track_temp,
            climate.rain_chance,
            3600.0,
            weather,
        )
        self.round = 0
        self.alive = list(range(len(entries)))
        self.results: list[list[QualiLap]] = []  # one sorted list per round
        self.grid: list[int] = []  # filled from the back as cars are eliminated

    @property
    def finished(self) -> bool:
        return self.round >= 3

    def water_at(self, release: Release) -> float:
        offset = {Release.EARLY: 120.0, Release.MIDDLE: 480.0, Release.LATE: 840.0}[release]
        t = self.round * 1200.0 + offset
        self.weather.advance(t)
        return self.weather.mean_water()

    def outlook(self) -> str:
        """What the garage can see out of the window before the round."""
        start = self.round * 1200.0
        rain = [self.weather.rain(start + m * 60.0, 1) for m in (2, 8, 14)]
        if max(rain) < 0.02:
            return "Track damp but improving" if self.weather.mean_water() > 0.05 else "Dry throughout"
        if rain[0] < 0.02:
            return "Rain expected before the end: go early"
        return "Rain now, easing later" if rain[2] < rain[0] else "Rain through the session"

    def _ai_call(self) -> QualiCall:
        r = self.rng.random()
        rain = [self.weather.rain(self.round * 1200.0 + m * 60.0, 1) for m in (2, 14)]
        if rain[0] < 0.02 < rain[1] and self.rng.random() < self.difficulty:
            return QualiCall(Release.EARLY, Risk.NORMAL, Compound.SOFT)  # sharp teams beat the rain
        release = Release.LATE if r < 0.5 else Release.MIDDLE if r < 0.85 else Release.EARLY
        risk = Risk.ALL_IN if self.round == 2 and self.rng.random() < 0.5 else Risk.NORMAL
        return QualiCall(release, risk, Compound.SOFT)

    def lap_time(self, index: int, call: QualiCall, water: float) -> QualiLap:
        e = self.entries[index]
        rng = self.rng
        car = pace.car_lap_loss(self.track.segments, e.power, e.aero)
        compound = call.compound
        if water > 0.10 and compound.is_dry:
            compound = Compound.WET if water > 0.55 else Compound.INTER
        grip = {Release.EARLY: 0.38, Release.MIDDLE: 0.18, Release.LATE: 0.0}[call.release]
        grip *= 0.5 + self.track.spec.evolution
        t = self.track.base_lap - 0.9 + pace.driver_loss(e.pace) + car + SPECS[compound].offset + grip
        t += water_loss(compound, water) * (1.0 + 0.0045 * (80 - e.wet_skill))
        t -= self.bonus.get(e.driver_id, 0.0) + e.setup + 0.12 * self.round
        spread = 0.08 + 0.0045 * (100 - e.consistency)
        note = ""
        if call.risk is Risk.ALL_IN:
            t -= 0.16
            spread *= 1.8
            if rng.random() < 0.09 + 0.002 * (100 - e.consistency):
                return QualiLap(index, None, compound, "deleted")
        elif call.risk is Risk.BANKER:
            t += 0.14
            spread *= 0.6
        traffic = {Release.EARLY: 0.03, Release.MIDDLE: 0.08, Release.LATE: 0.17}[call.release]
        if rng.random() < traffic:
            t += rng.uniform(0.2, 0.7)
            note = "traffic"
        return QualiLap(index, t + rng.gauss(0.0, spread), compound, note)

    def run_round(self, calls: dict[int, QualiCall] | None = None) -> list[QualiLap]:
        """Run one knockout round. ``calls`` holds the human strategists' choices by entry index."""
        if self.finished:
            raise RuntimeError("qualifying is over")
        calls = calls or {}
        chosen = {i: calls.get(i) or self._ai_call() for i in self.alive}
        laps: list[QualiLap] = []
        for release in Release:
            water = self.water_at(release)
            for i in self.alive:
                if chosen[i].release is release:
                    best = self.lap_time(i, chosen[i], water)
                    again = self.lap_time(i, QualiCall(release, Risk.BANKER, chosen[i].compound), water)
                    if best.time is None or (again.time is not None and again.time < best.time):
                        best = QualiLap(i, again.time, again.compound, best.note or again.note)
                    laps.append(best)
        laps.sort(key=lambda lap: (lap.time is None, lap.time or 0.0, lap.entry))
        self.results.append(laps)
        if self.round < 2:
            keep = min(KNOCKOUT[self.round], len(laps))
            self.grid = [lap.entry for lap in laps[keep:]] + self.grid
            self.alive = [lap.entry for lap in laps[:keep]]
        else:
            self.grid = [lap.entry for lap in laps] + self.grid
            self.alive = []
        self.round += 1
        return laps

    def run_all(self) -> list[int]:
        while not self.finished:
            self.run_round()
        return self.grid
