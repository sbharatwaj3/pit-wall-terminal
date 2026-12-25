"""The race engine.

Time advances in fixed ticks (0.25 s by default) and strategist decisions take effect on
tick boundaries. Between ticks the physics is event driven: each car carries the exact time
at which it will cross its next mini-sector boundary, and all the modelling (pace, tyres,
traffic, incidents) happens at those crossings. That makes a race exactly reproducible from
``RaceConfig`` + decisions, whether it is watched live or simulated flat out.
"""

from __future__ import annotations

import heapq
import math
import random
from bisect import bisect_right
from collections.abc import Iterable
from typing import Any

from . import fuel as fuel_model
from . import pace
from .fuel import DEPLOY, DEPLOY_GAIN, ENGINE, FUEL, HARVEST, EngineMode, FuelMode, segment_burn, weight_loss
from .loader import build_track
from .models import (
    Car,
    CommandKind,
    Decision,
    Entry,
    EventKind,
    Flag,
    Instruction,
    PitStop,
    RaceConfig,
    RaceEvent,
    ResultRow,
    Status,
    fmt_time,
)
from .overtake import ASSIST_GAP, MIN_GAP, contact_probability, pass_probability
from .scoring import POINTS, points_for
from .strategy import TWO_COMPOUND_PENALTY, Strategist, StrategyModel
from .track import N_SEGS, Segment, Track
from .tyres import DEAD, Compound, TyreSet, water_loss
from .weather import Front, Weather, make_weather

SC_LEAD_FACTOR = 1.55  # safety car pace, as a multiple of normal mini-sector time
SC_CATCH_FACTOR = 1.18
VSC_FACTOR = 1.38
RED_FACTOR = 1.45
STATIONARY = 2.35  # an average stop, already included in the track's pit loss
PIT_ENTRY_SHARE = 0.38
WARNINGS_PER_PENALTY = 3
FORECAST_COOLDOWN = 60.0
RED_FLAG_WAIT = 45.0
# With an explicit retirement risk: hazard shares, corrected for engine modes and for the fact that
# only a third of driver errors end a race. Fitted by simulation (see f1/bridge.py).
DNF_MECHANICAL = 0.44
DNF_ACCIDENT = 1.00


class Race:
    """A single race. Drive it with ``tick()`` (live) or ``run()`` (headless)."""

    def __init__(self, config: RaceConfig, decisions: Iterable[Decision] = ()) -> None:
        self.config = config
        self.track: Track = build_track(config.track)
        self.ticks = 0
        self.flag = Flag.GREEN
        self.flag_until = math.inf  # end time of a VSC
        self.sc_laps = 0
        self.yellow: list[float] = [0.0, 0.0, 0.0]  # local yellow end time per sector
        self.leader_lap = 0
        self.max_count = 0
        self.leader = 0
        self.rubber = 0.0  # car-laps of rubber on the line
        self.fastest: tuple[float, int] | None = None
        self.events: list[RaceEvent] = []
        self.decisions: list[Decision] = []
        self.scripted = sorted(decisions, key=lambda d: d.tick)
        self.script_pos = 0
        self.was_wet = False
        self.raining = False
        self.neutralised = 0  # number of SC/VSC/red periods, for the report
        self.box_free: dict[str, float] = {}
        self.forecast_at = -FORECAST_COOLDOWN
        self.precise_forecast = False
        self.finishers = 0
        self.passes = 0
        self.controlled = set(config.controlled)
        self.auto: set[int] = set()  # controlled cars delegated to the AI
        self.exits: list[list[tuple[float, int]]] = [[] for _ in range(N_SEGS)]

        root = random.Random(config.seed)
        expected = self.track.base_lap * config.laps * 1.03
        climate = config.track.climate
        self.weather: Weather = make_weather(
            random.Random(root.getrandbits(64)),
            climate.air_temp,
            climate.track_temp,
            climate.rain_chance,
            expected,
            config.weather,
            [Front(f.start, f.duration, f.peak, f.lag) for f in config.fronts] if config.fronts is not None else None,
        )
        # short races and challenge scenarios (which start mid-race) waive the two-compound rule
        self.two_compounds = config.laps >= 10 and all(e.gap is None for e in config.entries)
        self.model = StrategyModel(config.track, self.weather.track_temp, config.laps, two_compounds=self.two_compounds)
        self.rng = random.Random(root.getrandbits(64))
        self.strategists = [
            Strategist(i, self._skill(e, config.difficulty), random.Random(root.getrandbits(64)))
            for i, e in enumerate(config.entries)
        ]
        self.cars = [self._make_car(i, e, random.Random(root.getrandbits(64))) for i, e in enumerate(config.entries)]
        self.was_wet = self.weather.is_wet
        self.raining = self.weather.raining()
        self.heap: list[tuple[float, int]] = []
        self._start()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _skill(entry: Entry, difficulty: float) -> float:
        return min(1.0, max(0.05, difficulty * (0.75 + entry.pit_crew / 350.0)))

    def _make_car(self, index: int, e: Entry, rng: random.Random) -> Car:
        cfg = self.config
        compound = e.compound or self.strategists[index].choose_start(self)
        inconsistent = (100.0 - e.consistency) / 100.0
        form = rng.gauss(0.0, 0.10 + 0.30 * inconsistent)  # how today is going
        if e.form_noise is not None:
            form *= e.form_noise / (0.10 + 0.30 * inconsistent)
        driver = pace.driver_loss(e.pace) + form - e.setup
        static = [seg.share * (driver + pace.car_loss(seg, e.power, e.aero)) for seg in self.track.segments]
        # shorter races are riskier per lap, so that they are not free of drama
        scale = cfg.incidents * math.sqrt(60.0 / cfg.laps)
        h_mech = scale * (0.010 + 0.0030 * (100.0 - e.reliability)) / 60.0
        h_error = scale * 0.0011 * (0.45 + 2.2 * inconsistent) * (0.6 + e.aggression / 160.0)
        if e.dnf_risk is not None:  # share the requested risk between the machine and the wall
            hazard = -math.log(1.0 - e.dnf_risk)
            h_mech = cfg.incidents * hazard * DNF_MECHANICAL / cfg.laps
            h_error = cfg.incidents * hazard * DNF_ACCIDENT / (cfg.laps + 6.0)
        tyre = TyreSet(compound, wear=e.wear)
        if e.gap is not None:
            tyre.temp = 90.0 if compound.is_dry else 65.0
            tyre.laps = round(e.wear / max(self.model.wear_lap.get(compound, 0.03), 1e-3))
        return Car(
            index=index,
            entry=e,
            tyre=tyre,
            fuel=fuel_model.start_fuel(self.track.spec.length_km, cfg.laps) * e.fuel_factor,
            rng=rng,
            static=static,
            noise=0.10 + 0.55 * inconsistent,
            management=1.22 - 0.0026 * e.tyre_management + 0.0006 * (e.aggression - 60.0),
            h_mech=h_mech,
            h_error=h_error,
            h_limits=cfg.incidents * 0.020 * (0.3 + 2.0 * inconsistent) * (e.aggression / 65.0),
            used={compound},
        )

    def _start(self) -> None:
        self._emit(0.0, EventKind.START, text=self.track.name)
        for car in self.cars:
            e = car.entry
            if e.gap is None:  # standing start: reactions scramble the grid a little
                launch = 0.22 * car.index + max(-0.2, car.rng.gauss(0.0, 0.16)) + 0.004 * (90.0 - e.racecraft)
            else:
                launch = e.gap
            car.enter = car.lap_start = max(0.0, launch)
        for car in sorted(self.cars, key=lambda c: (c.enter, c.index)):
            self._enter(car, 0, car.enter)

    # ------------------------------------------------------------------ clock
    @property
    def time(self) -> float:
        return self.ticks * self.config.dt

    @property
    def finished(self) -> bool:
        return not self.heap and not any(c.status is Status.HELD for c in self.cars)

    def tick(self, n: int = 1) -> None:
        """Advance ``n`` ticks."""
        for _ in range(n):
            self._apply_script()
            self.ticks += 1
            self._drain(self.ticks * self.config.dt)

    def run_until(self, time: float) -> None:
        """Advance to the last tick at or before ``time`` (same result as ticking)."""
        target = int(time / self.config.dt + 1e-9)
        while self.ticks < target and not self.finished:
            nxt = target
            if self.script_pos < len(self.scripted):
                nxt = min(target, max(self.ticks + 1, self.scripted[self.script_pos].tick))
            self._apply_script()
            self.ticks = nxt
            self._drain(nxt * self.config.dt)

    def run(self) -> Race:
        """Simulate to the end."""
        while not self.finished:
            self.run_until(self.time + 600.0)
        return self

    def _drain(self, until: float) -> None:
        heap = self.heap
        while heap and heap[0][0] <= until:
            t, i = heapq.heappop(heap)
            self._cross(self.cars[i], t)

    # ------------------------------------------------------------------ decisions
    def _apply_script(self) -> None:
        while self.script_pos < len(self.scripted) and self.scripted[self.script_pos].tick <= self.ticks:
            d = self.scripted[self.script_pos]
            self.script_pos += 1
            self.command(d.car, d.kind, d.value)

    def command(self, car_index: int, kind: CommandKind, value: str = "") -> bool:
        """Apply a strategist decision now and log it for the replay. Returns False if refused."""
        car = self.cars[car_index]
        if car_index not in self.controlled or not car.active or self.flag is Flag.CHEQUERED:
            return False
        note = ""
        if kind is CommandKind.PIT:
            compound = Compound(value)
            if car.lap >= self.config.laps - 1 and car.status is not Status.HELD:
                return False
            car.pit_request = compound
            note = f"box this lap, {compound.value}"
        elif kind is CommandKind.CANCEL_PIT:
            if car.pit_request is None or car.pitting:
                return False
            car.pit_request = None
            note = "stay out"
        elif kind is CommandKind.ENGINE:
            car.engine = EngineMode(value)
            note = f"engine {value}"
        elif kind is CommandKind.FUEL:
            car.fuel_mode = FuelMode(value)
            note = f"fuel {value}"
        elif kind is CommandKind.INSTRUCT:
            car.instruction = Instruction(value)
            note = value.replace("_", " ")
        elif kind is CommandKind.AUTO:
            self.strategists[car_index].planned = False
            (self.auto.add if value == "on" else self.auto.discard)(car_index)
            note = f"auto strategist {value}"
        elif kind is CommandKind.FORECAST:
            if self.time - self.forecast_at < FORECAST_COOLDOWN:
                return False
            self.forecast_at = self.time
            self.precise_forecast = True
            self._emit(self.time, EventKind.FORECAST, car)
        if note:
            self._emit(self.time, EventKind.COMMAND, car, text=note)
        self.decisions.append(Decision(self.ticks, car_index, kind, value))
        return True

    def is_ai(self, car_index: int) -> bool:
        return car_index not in self.controlled or car_index in self.auto

    # ------------------------------------------------------------------ crossings
    def _emit(
        self,
        t: float,
        kind: EventKind,
        car: Car | None = None,
        other: Car | None = None,
        text: str = "",
        value: float = 0.0,
    ) -> None:
        lap = min((car.lap if car else self.leader_lap) + 1, self.config.laps)
        self.events.append(
            RaceEvent(t, lap, kind, car.index if car else None, other.index if other else None, text, value)
        )

    def _cross(self, car: Car, t: float) -> None:
        """``car`` completes its current mini-sector at time ``t``."""
        if t >= self.weather.now + 5.0:
            self.weather.advance(t)
            self._watch_weather(t)
        if self.flag is Flag.VSC and t >= self.flag_until:
            self.flag = Flag.GREEN
            self._emit(t, EventKind.GREEN)

        times = car.times
        times.append(t)
        if len(times) > self.max_count:
            self.max_count = len(times)
            if self.leader != car.index:
                old = self.cars[self.leader]
                if car.lap >= 1 or car.seg > 12:
                    self._emit(t, EventKind.LEAD, car, old)
                self.leader = car.index

        k = car.seg + 1
        if k % 8 == 0:
            start = car.lap_start + sum(car.sectors)
            car.sectors.append(t - start)
        if k == N_SEGS:
            resume = self._line(car, t)
            if resume is None:
                return
            t, k = resume, 0
        elif k == N_SEGS - 1:
            can_stop = car.lap < self.config.laps - 1 and self.flag not in (Flag.RED, Flag.CHEQUERED)
            if self.is_ai(car.index) and can_stop:
                call = self.strategists[car.index].call(self, car, t)
                if call is not None:
                    car.pit_request = call
            if car.pit_request is not None and can_stop:
                car.pitting = True
                car.status = Status.PIT
                self._emit(t, EventKind.PIT_IN, car, text=car.pit_request.value)
        self._enter(car, k, t)

    def _enter(self, car: Car, k: int, t: float) -> None:
        """Work out how long the next mini-sector takes and schedule the crossing."""
        seg = self.track.segments[k]
        share = seg.share
        sector = seg.sector
        flag = self.flag
        water = self.weather.line[sector]
        tyre = car.tyre
        entry = car.entry
        rng = car.rng
        racing = flag is Flag.GREEN or flag is Flag.CHEQUERED
        instruction = car.instruction
        engine = ENGINE[car.engine]
        fuel_mode = FUEL[car.fuel_mode]

        if racing:
            load = 1.0
            loss = tyre.pace_loss() + weight_loss(car.fuel) + engine.pace + fuel_mode.pace + car.damage
            loss += car.lap_noise
            if car.fuel < 0.0:
                loss += fuel_model.VAPOUR_LOSS
            if instruction is Instruction.PUSH:
                loss -= 0.30
                load = 1.08
            elif instruction is Instruction.DEFEND:
                loss += 0.16
                load = 1.03
            elif instruction is Instruction.LET_BY:
                loss += 0.25
                load = 0.94
            if water > 0.0:
                skill = 1.0 + 0.0045 * (80.0 - entry.wet_skill)
                loss += water_loss(tyre.compound, water) * skill
            rubber = self.rubber
            loss += self.track.spec.evolution * 1.6 * (1.0 - rubber / (rubber + 260.0))
            if (instruction is Instruction.PUSH and car.battery > 0.03) or car.battery > 0.85:
                car.battery = max(0.0, car.battery - DEPLOY * share)
                loss -= DEPLOY_GAIN
            else:
                car.battery = min(1.0, car.battery + HARVEST * share)
            dt = seg.base + car.static[k] + share * loss + rng.gauss(0.0, car.noise) * share * 1.5
            car.loss = loss + car.static[k] / share
            if car.following < 1.3:
                dt += share * 0.45 * seg.aero * (1.3 - car.following)
                load += 0.03
                if seg.zone and car.following < ASSIST_GAP and car.lap >= 1 and water < 0.1:
                    dt -= 0.055  # slipstream plus the overtake aid
            if car.pitting and k in (0, N_SEGS - 1):
                load = 0.7
        else:
            load = 0.55
            loss = 0.0
            car.battery = min(1.0, car.battery + HARVEST * share)
            if flag is Flag.SC:
                factor = SC_LEAD_FACTOR if car.index == self.leader else SC_CATCH_FACTOR
            elif flag is Flag.VSC:
                factor = VSC_FACTOR
            else:
                factor = RED_FACTOR
            dt = seg.base * factor + 0.3 * car.static[k] + share * 0.35 * water_loss(tyre.compound, water)

        if car.delay:
            dt += car.delay
            car.delay = 0.0
        # -- consumables
        length = self.track.spec.length_km
        abrasion = self.track.spec.abrasion * car.management
        tyre.run(share, length * share, load, abrasion, self.weather.track_temp, water)
        car.fuel -= segment_burn(length, share, car.engine, car.fuel_mode, 1.0 if racing else 0.55)
        self.rubber += share if water < 0.08 else -share * 0.4 * min(1.0, self.rubber / 50.0)

        car.seg = k
        car.enter = t
        if car.pitting:
            pit_loss = self.track.spec.pit_loss_s - STATIONARY
            if k == N_SEGS - 1:
                dt = seg.base + pit_loss * PIT_ENTRY_SHARE + share * 2.0
            else:  # rejoin
                dt = seg.base + pit_loss * (1.0 - PIT_ENTRY_SHARE) + share * 2.0
                car.pitting = False
                car.status = Status.RUNNING
            car.following = 99.0
            free = t + max(dt, 0.2)
            self._insert_exit(k, free, car.index)
        else:
            free = self._traffic(car, seg, t, t + max(dt, seg.base * 0.7), racing)
        car.exit = free
        heapq.heappush(self.heap, (free, car.index))
        if racing and not car.pitting:
            self._incidents(car, seg, t, instruction, water)

    # ------------------------------------------------------------------ traffic
    def _insert_exit(self, k: int, exit_time: float, index: int) -> None:
        lst = self.exits[k]
        if len(lst) > 24:
            del lst[:4]
        i = len(lst)
        while i > 0 and lst[i - 1][0] > exit_time:
            i -= 1
        lst.insert(i, (exit_time, index))

    def _traffic(self, car: Car, seg: Segment, t: float, free: float, racing: bool) -> float:
        """Resolve conflicts with cars already committed to this mini-sector."""
        lst = self.exits[seg.index]
        cars = self.cars
        no_passing = not racing or t < self.yellow[seg.sector]
        opening = car.lap == 0
        gap_min = MIN_GAP if racing else 0.40
        ceiling = math.inf  # must finish before a car we have just passed
        passed: list[Car] = []
        slot = math.inf
        j = len(lst) - 1
        while j >= 0:
            ahead_exit, other_index = lst[j]
            if free >= ahead_exit + gap_min:
                break
            other = cars[other_index]
            if not other.active or other.pitting or other_index == car.index:
                j -= 1
                continue
            lapping = car.lap > other.lap
            if lapping and (racing or self.flag is Flag.SC):
                other.delay += 0.35 if racing else 0.0
                ok = True
            elif (other.lap > car.lap and not racing) or no_passing:
                ok = False
            else:
                teammates = other.entry.team_id == car.entry.team_id
                if teammates and other.instruction is Instruction.LET_BY:
                    ok = True
                    other.delay += 0.4
                else:
                    ok = car.rng.random() < pass_probability(car, other, seg, opening)
                    if not ok and car.rng.random() < 0.25:
                        self._maybe_contact(car, other, t, opening)
            slot = min(free, ahead_exit - 0.12)
            if ok:
                # is there really room between this car and the next one up the road?
                room = True
                for m in range(j - 1, -1, -1):
                    if lst[m][1] != car.index and cars[lst[m][1]].active:
                        room = slot > lst[m][0] + 0.06
                        break
                if room and slot > t:
                    if not lapping:
                        passed.append(other)
                    ceiling = ahead_exit
                    free = slot
                    j -= 1
                    # directly behind the next car now: settle there without a second lunge
                    if j >= 0 and free < lst[j][0] + gap_min and cars[lst[j][1]].active:
                        ahead_exit = lst[j][0]
                        free = min(max(free, ahead_exit + 0.06), ceiling - 0.03)
                        break
                    continue
            # stuck: hang back to breathe in the corners, close right up in the zones
            air = 0.12 if seg.zone else 0.55
            free = max(free, ahead_exit + gap_min + (car.rng.random() * air if racing else 0.0))
            if free >= ceiling:
                free = (ahead_exit + ceiling) / 2
            break
        # gap to whatever is now directly ahead
        gap = 99.0
        for m in range(len(lst) - 1, -1, -1):
            e, i = lst[m]
            if e <= free and cars[i].active and i != car.index:
                gap = free - e
                break
        car.following = gap
        self._insert_exit(seg.index, free, car.index)
        for other in passed:
            other.delay += 0.10
            car.battery = max(0.0, car.battery - 0.12)
            self.passes += 1
            if car.lap > 0 or car.seg > 10:
                self._emit(t, EventKind.OVERTAKE, car, other, text=self._where(seg))
        return free

    def _where(self, seg: Segment) -> str:
        corner = self.track.nearest_corner(seg.end % 1.0)
        return corner.name if corner else f"sector {seg.sector + 1}"

    def _maybe_contact(self, car: Car, other: Car, t: float, opening: bool) -> None:
        if car.rng.random() >= contact_probability(car, other, opening) * self.config.incidents:
            return
        for victim, risk in ((car, 0.55), (other, 0.35)):
            if victim.rng.random() < risk:
                victim.damage += victim.rng.uniform(0.3, 1.1)
                victim.delay += victim.rng.uniform(0.5, 3.0)
                self._emit(t, EventKind.DAMAGE, victim, other if victim is car else car, value=victim.damage)
        if car.rng.random() < 0.40:
            self._penalise(car, t, 5.0, "causing a collision")

    # ------------------------------------------------------------------ incidents
    def _incidents(self, car: Car, seg: Segment, t: float, instruction: Instruction, water: float) -> None:
        share = seg.share
        engine = ENGINE[car.engine]
        mech = car.h_mech * engine.stress * FUEL[car.fuel_mode].stress
        error = car.h_error
        limits = car.h_limits
        tyre = car.tyre
        if water > 0.03:
            mismatch = water_loss(tyre.compound, water)
            error *= 1.0 + 1.5 * water + 0.45 * max(0.0, mismatch - 3.0)
            limits *= 0.5
        if instruction is Instruction.PUSH:
            error *= 1.5
            limits *= 1.7
        if car.lap == 0:
            error *= 5.0
            limits = 0.0
        puncture = 0.0
        if tyre.wear > 0.93:
            puncture = 0.12 * (tyre.wear - 0.93) * self.config.incidents
            error *= 1.6
        total = (mech + error + limits + puncture) * share
        u = car.rng.random()
        if u >= total:
            if car.fuel < -fuel_model.VAPOUR * fuel_model.lap_burn(self.track.spec.length_km):
                self._retire(car, t, EventKind.NO_FUEL, "out of fuel")
            elif tyre.wear > 0.86 and not car.cliff_called:
                car.cliff_called = True
                self._emit(t, EventKind.TYRE_CLIFF, car, value=tyre.wear)
            return
        u /= share
        if u < mech:
            if self.config.incidents:
                part = car.rng.choice(("gearbox", "power unit", "hydraulics", "brakes", "electrics", "cooling"))
                self._retire(car, t, EventKind.FAILURE, part)
            return
        u -= mech
        if u < error:
            self._error(car, seg, t)
            return
        u -= error
        if u < limits:
            car.warnings += 1
            if car.warnings > WARNINGS_PER_PENALTY:
                car.warnings = 0
                self._penalise(car, t, 5.0, "track limits")
            else:
                self._emit(t, EventKind.WARNING, car, text=self._where(seg), value=car.warnings)
            return
        car.delay += car.rng.uniform(12.0, 24.0)
        tyre.wear = max(tyre.wear, DEAD)
        self._emit(t, EventKind.PUNCTURE, car)
        if car.pit_request is None and self.is_ai(car.index):
            car.pit_request = tyre.compound

    def _error(self, car: Car, seg: Segment, t: float) -> None:
        roll = car.rng.random()
        self.yellow[seg.sector] = max(self.yellow[seg.sector], t + 18.0)
        if roll < 0.46:
            lost = car.rng.uniform(2.5, 11.0)
            car.delay += lost
            self._emit(t, EventKind.SPIN, car, text=self._where(seg), value=lost)
        elif roll < 0.68:
            car.damage += car.rng.uniform(0.4, 1.3)
            car.delay += car.rng.uniform(1.0, 5.0)
            self._emit(t, EventKind.DAMAGE, car, text=self._where(seg), value=car.damage)
        else:
            self._retire(car, t, EventKind.CRASH, self._where(seg))

    def _retire(self, car: Car, t: float, kind: EventKind, why: str) -> None:
        car.status = Status.OUT
        car.out_reason = {EventKind.CRASH: "accident", EventKind.NO_FUEL: "out of fuel"}.get(kind, why)
        car.pit_request = None
        self.heap[:] = [h for h in self.heap if h[1] != car.index]  # in place: _drain holds a reference
        heapq.heapify(self.heap)
        for lst in self.exits:
            lst[:] = [e for e in lst if e[1] != car.index]
        self._emit(t, kind, car, text=why)
        sector = car.seg // 8
        self.yellow[sector] = max(self.yellow[sector], t + 40.0)
        roll = self.rng.random()
        if kind is EventKind.CRASH:
            red, sc, vsc = 0.09, 0.62, 0.85
        else:
            red, sc, vsc = 0.0, 0.14, 0.42
        if roll < red:
            self._red_flag(t)
        elif roll < sc:
            self._safety_car(t)
        elif roll < vsc:
            self._virtual(t)

    # ------------------------------------------------------------------ race control
    def _laps_left(self) -> int:
        return self.config.laps - self.leader_lap

    def _safety_car(self, t: float) -> None:
        if self.flag in (Flag.SC, Flag.RED, Flag.CHEQUERED) or self._laps_left() < 2:
            return
        self.flag = Flag.SC
        self.neutralised += 1
        self.sc_laps = self.rng.choice((3, 3, 4, 4, 5))
        self._emit(t, EventKind.SAFETY_CAR)

    def _virtual(self, t: float) -> None:
        if self.flag is not Flag.GREEN or self._laps_left() < 2:
            return
        self.flag = Flag.VSC
        self.neutralised += 1
        self.flag_until = t + self.rng.uniform(75.0, 170.0)
        self._emit(t, EventKind.VSC)

    def _red_flag(self, t: float) -> None:
        if self.flag in (Flag.RED, Flag.CHEQUERED):
            return
        if self._laps_left() < 5:
            self._safety_car(t)
            return
        self.flag = Flag.RED
        self.neutralised += 1
        # Everyone parks behind the leader on the lap the leader is on. Without this, cars that had
        # not reached the line when the flag came out would be left a lap behind.
        active = [c for c in self.cars if c.active]
        if active:
            leader = max(active, key=lambda c: (len(c.times), -c.index))
            for car in active:
                laps_down = (len(leader.times) - len(car.times)) // N_SEGS
                car.hold_lap = leader.lap + 1 - laps_down
        self._emit(t, EventKind.RED_FLAG)

    def _resume_from_red(self) -> None:
        """Everyone is parked: free tyre changes, then a rolling restart in race order."""
        held = [self.cars[i] for i in self.ranking() if self.cars[i].status is Status.HELD]
        start = max(c.times[-1] for c in held) + RED_FLAG_WAIT
        self.weather.advance(start)
        water = self.weather.mean_water()
        self.exits = [[] for _ in range(N_SEGS)]
        self.flag = Flag.GREEN
        for n, car in enumerate(held):
            left = self.config.laps - car.lap
            choice = car.pit_request
            if choice is None:
                if water > 0.12:
                    choice = Compound.WET if water > 0.55 else Compound.INTER
                else:
                    choice = self.model.best_plan(left, None, car.used, first_pit_factor=0.0).stops[0][1]
            old = car.tyre.compound
            car.tyre = TyreSet(choice)
            car.used.add(choice)
            car.stops.append(PitStop(car.lap, start, old, choice, 0.0))
            car.pit_request = None
            car.damage = 0.0
            car.cliff_called = False
            car.status = Status.RUNNING
            self.strategists[car.index].planned = False
            car.lap_start = start + 0.8 * n
            car.lap_noise = 0.0
        self._emit(start, EventKind.RESTART)
        for car in held:
            self._enter(car, 0, car.lap_start)

    def _penalise(self, car: Car, t: float, seconds: float, why: str) -> None:
        car.pending.append(seconds)
        car.penalty_total += seconds
        self._emit(t, EventKind.PENALTY, car, text=why, value=seconds)

    def _watch_weather(self, t: float) -> None:
        if not self.weather.fronts:
            return
        raining = self.weather.raining()
        if raining != self.raining:
            self.raining = raining
            self._emit(t, EventKind.RAIN if raining else EventKind.RAIN_STOPS)
        wet = self.weather.is_wet
        if self.was_wet and not wet and not raining:
            self._emit(t, EventKind.TRACK_DRY)
        self.was_wet = wet

    # ------------------------------------------------------------------ the line
    def _line(self, car: Car, t: float) -> float | None:
        """Lap completed. Returns when the car starts the next lap, or None if it stops here."""
        lap_time = t - car.lap_start
        car.lap += 1
        car.lap_times.append(lap_time)
        car.compounds.append(car.tyre.compound)
        car.last_sectors = car.sectors
        car.sectors = []
        car.lap_start = t
        if lap_time < car.best_lap:
            car.best_lap = lap_time
        if self.flag is Flag.GREEN and (self.fastest is None or lap_time < self.fastest[0]) and car.lap > 1:
            self.fastest = (lap_time, car.index)
            if car.lap > 4:
                self._emit(t, EventKind.FASTEST_LAP, car, value=lap_time)
        car.lap_noise = car.rng.gauss(0.0, car.noise * 0.55)

        if car.lap > self.leader_lap:
            self.leader_lap = car.lap
            self._leader_lap(t)
        car.positions.append(self._position_at_line(car))

        if self.flag is Flag.CHEQUERED or car.lap >= self.config.laps:
            if self.flag is not Flag.CHEQUERED:
                self.flag = Flag.CHEQUERED
                self._emit(t, EventKind.CHEQUERED, car)
            self._finish(car, t)
            return None
        if self.flag is Flag.RED and car.lap >= car.hold_lap:
            car.status = Status.HELD
            car.pitting = False
            running = any(c.status in (Status.RUNNING, Status.PIT) for c in self.cars)
            if not running:
                self._resume_from_red()
            return None
        if self.is_ai(car.index):
            self.strategists[car.index].manage(self, car)
        elif not car.low_fuel_called:
            have = fuel_model.laps_of_fuel(car.fuel, self.track.spec.length_km, EngineMode.STANDARD, FuelMode.NORMAL)
            if have < self.config.laps - car.lap - 0.4:
                car.low_fuel_called = True
                self._emit(t, EventKind.LOW_FUEL, car, value=self.config.laps - car.lap - have)
        if car.pitting:
            return self._pit_stop(car, t)
        return t

    def _leader_lap(self, t: float) -> None:
        if self.flag is Flag.SC:
            self.sc_laps -= 1
            if self.sc_laps == 1:
                self._emit(t, EventKind.SC_ENDING)
            elif self.sc_laps <= 0:
                self.flag = Flag.GREEN
                self._emit(t, EventKind.GREEN)

    def _position_at_line(self, car: Car) -> int:
        n, t = len(car.times), car.times[-1]
        ahead = 1
        for c in self.cars:
            if c is not car and c.status is not Status.OUT:
                m = len(c.times)
                if m > n or (m == n and (c.times[-1], c.index) < (t, car.index)):
                    ahead += 1
        return ahead

    def _pit_stop(self, car: Car, t: float) -> float:
        rng = car.rng
        team = car.entry.team_id
        crew = car.entry.pit_crew
        wait = max(0.0, self.box_free.get(team, 0.0) - t)
        work = max(1.75, STATIONARY + rng.gauss(0.0, 0.16) + 0.012 * (82.0 - crew))
        if rng.random() < 0.055 * (1.4 - crew / 100.0) * 2.0:
            work += rng.uniform(1.5, 7.0)  # a wheel nut with opinions
        if car.damage > 0.25:
            work += 5.0
            car.damage = 0.0
        served = 0.0
        if car.pending:
            served = sum(car.pending)
            car.pending = []
            self._emit(t, EventKind.PENALTY_SERVED, car, value=served)
        new = car.pit_request or car.tyre.compound
        stationary = wait + served + work
        release = t + stationary
        self.box_free[team] = release + 1.0
        old = car.tyre.compound
        car.stops.append(PitStop(car.lap, t, old, new, stationary))
        car.tyre = TyreSet(new)
        car.used.add(new)
        car.pit_request = None
        car.cliff_called = False
        self._emit(release, EventKind.PIT_OUT, car, text=new.value, value=stationary)
        if rng.random() < 0.006 * self.config.incidents * (0.5 + car.entry.aggression / 100.0):
            self._penalise(car, release, 5.0, "speeding in the pit lane")
        close = any(
            c.pitting and c is not car and c.stops and abs(c.stops[-1].time + c.stops[-1].stationary - release) < 0.8
            for c in self.cars
        )
        if close and rng.random() < 0.22 * self.config.incidents:
            self._penalise(car, release, 5.0, "unsafe release")
        return release

    def _finish(self, car: Car, t: float) -> None:
        dry = {c for c in car.used if c.is_dry}
        treaded = any(not c.is_dry for c in car.used)
        if self.two_compounds and len(dry) < 2 and not treaded:
            self._penalise(car, t, TWO_COMPOUND_PENALTY, "using only one dry compound")
        car.status = Status.FINISHED
        car.pitting = False
        car.finish_time = t + sum(car.pending)
        self.finishers += 1
        self._emit(t, EventKind.FINISH, car, value=self.finishers)

    # ------------------------------------------------------------------ queries
    def ranking(self) -> list[int]:
        """Car indices in running order. Always a permutation of all cars; retirements last."""

        def key(c: Car) -> tuple[bool, int, float, int]:
            return (c.status is Status.OUT, -len(c.times), c.times[-1] if c.times else c.enter, c.index)

        return [c.index for c in sorted(self.cars, key=key)]

    def neighbours(self, index: int) -> tuple[Car | None, Car | None]:
        order = [i for i in self.ranking() if self.cars[i].status is not Status.OUT]
        if index not in order:
            return None, None
        p = order.index(index)
        ahead = self.cars[order[p - 1]] if p > 0 else None
        behind = self.cars[order[p + 1]] if p + 1 < len(order) else None
        return ahead, behind

    @staticmethod
    def gap_between(ahead: Car, behind: Car) -> float:
        """Time between two cars at the last boundary both have crossed. Never negative."""
        n = min(len(ahead.times), len(behind.times))
        if n == 0:
            return max(0.0, behind.lap_start - ahead.lap_start)  # still on the way to the first boundary
        return max(0.0, behind.times[n - 1] - ahead.times[n - 1])

    def gaps(self) -> list[tuple[int, float, float]]:
        """(car, gap to leader, interval) in ranking order; intervals sum to the gap."""
        out: list[tuple[int, float, float]] = []
        total = 0.0
        prev: Car | None = None
        for i in self.ranking():
            car = self.cars[i]
            interval = 0.0
            if prev is not None and car.status is not Status.OUT:
                interval = self.gap_between(prev, car)
            total += interval
            out.append((i, total, interval))
            if car.status is not Status.OUT:
                prev = car
        return out

    def recent_stoppers(self, now: float, window: float) -> list[Car]:
        return [c for c in self.cars if c.stops and now - c.stops[-1].time < window and c.status is Status.RUNNING]

    def progress(self, car: Car) -> float:
        """Lap-distance fraction right now, for the track map."""
        if car.exit <= car.enter or car.status in (Status.HELD, Status.FINISHED):
            return 0.0
        if self.time < car.enter:
            return self.track.segments[car.seg].start
        return self.track.lap_fraction(car.seg, (self.time - car.enter) / (car.exit - car.enter))

    def current_lap(self) -> int:
        return min(self.leader_lap + 1, self.config.laps)

    def laps_of_fuel(self, car: Car) -> float:
        return fuel_model.laps_of_fuel(car.fuel, self.track.spec.length_km, car.engine, car.fuel_mode)

    def classification(self) -> list[ResultRow]:
        """Final (or provisional) result with unserved penalties applied."""

        def key(c: Car) -> tuple[bool, int, float, int]:
            if c.status is Status.OUT:
                return (True, -len(c.times), c.times[-1] if c.times else 0.0, c.index)
            t = c.finish_time if c.finish_time is not None else (c.times[-1] if c.times else c.enter)
            progress = c.lap if c.finish_time is not None else len(c.times) / N_SEGS
            return (False, -int(progress * N_SEGS), t, c.index)

        ordered = sorted(self.cars, key=key)
        winner = ordered[0]
        fastest_car = self.fastest[1] if self.fastest else None
        rows = []
        for pos, c in enumerate(ordered, 1):
            classified = c.status is not Status.OUT
            time = c.finish_time if classified else None
            if not classified:
                gap = "DNF"
            elif pos == 1:
                gap = fmt_time(time) if time is not None else "leader"
            elif c.lap < winner.lap:
                down = winner.lap - c.lap
                gap = f"+{down} lap{'s' if down > 1 else ''}"
            elif time is not None and winner.finish_time is not None:
                gap = f"+{time - winner.finish_time:.3f}"
            else:
                gap = ""
            rows.append(
                ResultRow(
                    position=pos,
                    car=c.index,
                    driver_id=c.entry.driver_id,
                    driver=c.entry.driver,
                    code=c.entry.code,
                    team_id=c.entry.team_id,
                    team=c.entry.team,
                    color=c.entry.color,
                    grid=c.index + 1,
                    laps=c.lap,
                    time=time,
                    gap=gap,
                    best_lap=c.best_lap if c.lap_times else None,
                    stops=len([s for s in c.stops if s.stationary > 0]),
                    status="Finished" if classified else c.out_reason,
                    points=points_for(
                        pos,
                        classified,
                        fastest_car == c.index,
                        self.config.points if self.config.points is not None else POINTS,
                        self.config.fastest_lap_points,
                    ),
                )
            )
        return rows

    def fingerprint(self) -> str:
        """Compact digest of everything that matters; equal fingerprints mean equal races."""
        import hashlib

        h = hashlib.sha256()
        for c in self.cars:
            h.update(
                repr((c.index, c.status.value, c.lap, c.times, round(c.fuel, 9), c.finish_time, c.lap_times)).encode()
            )
        h.update(repr([(e.time, e.kind.value, e.car, e.other) for e in self.events]).encode())
        return h.hexdigest()

    def events_between(self, start: float, end: float) -> list[RaceEvent]:
        """Events with start < time <= end. Event times are nearly, but not strictly, sorted."""
        hi = bisect_right(self.events, end + 40.0, key=lambda e: e.time)
        return [e for e in self.events[:hi] if start < e.time <= end]

    # ------------------------------------------------------------------ pickling (replay checkpoints)
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["track"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.track = build_track(self.config.track)
