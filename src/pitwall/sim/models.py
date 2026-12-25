"""Data that flows in and out of the race engine: configuration, decisions, events, car state."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .fuel import EngineMode, FuelMode
from .specs import DriverSpec, GridSpec, TeamSpec, TrackSpec
from .tyres import Compound, TyreSet


class Status(StrEnum):
    RUNNING = "running"
    PIT = "pit"
    HELD = "held"  # stationary under a red flag
    FINISHED = "finished"
    OUT = "out"


class Flag(StrEnum):
    GREEN = "green"
    VSC = "vsc"
    SC = "sc"
    RED = "red"
    CHEQUERED = "chequered"


class Instruction(StrEnum):
    NEUTRAL = "neutral"
    PUSH = "push"
    DEFEND = "defend"
    LET_BY = "let_by"


class CommandKind(StrEnum):
    PIT = "pit"  # value: compound
    CANCEL_PIT = "cancel_pit"
    ENGINE = "engine"
    FUEL = "fuel"
    INSTRUCT = "instruct"
    FORECAST = "forecast"
    AUTO = "auto"  # value: "on" / "off", hands the car to the AI strategist


class EventKind(StrEnum):
    START = "start"
    OVERTAKE = "overtake"
    LEAD = "lead"
    PIT_IN = "pit_in"
    PIT_OUT = "pit_out"
    FASTEST_LAP = "fastest_lap"
    SAFETY_CAR = "safety_car"
    SC_ENDING = "sc_ending"
    VSC = "vsc"
    GREEN = "green"
    RED_FLAG = "red_flag"
    RESTART = "restart"
    FAILURE = "failure"
    CRASH = "crash"
    SPIN = "spin"
    DAMAGE = "damage"
    PUNCTURE = "puncture"
    NO_FUEL = "no_fuel"
    LOW_FUEL = "low_fuel"
    WARNING = "warning"
    PENALTY = "penalty"
    PENALTY_SERVED = "penalty_served"
    RAIN = "rain"
    RAIN_STOPS = "rain_stops"
    TRACK_DRY = "track_dry"
    TYRE_CLIFF = "tyre_cliff"
    FORECAST = "forecast"
    COMMAND = "command"
    CHEQUERED = "chequered"
    FINISH = "finish"


MAJOR_EVENTS = frozenset(
    {
        EventKind.START, EventKind.LEAD, EventKind.SAFETY_CAR, EventKind.VSC, EventKind.RED_FLAG,
        EventKind.RESTART, EventKind.FAILURE, EventKind.CRASH, EventKind.NO_FUEL, EventKind.PENALTY,
        EventKind.RAIN, EventKind.TRACK_DRY, EventKind.CHEQUERED,
    }
)  # fmt: skip


@dataclass(slots=True, frozen=True)
class RaceEvent:
    time: float
    lap: int  # lap of the car concerned, or of the leader
    kind: EventKind
    car: int | None = None
    other: int | None = None
    text: str = ""
    value: float = 0.0


@dataclass(slots=True, frozen=True)
class Decision:
    """A strategist input, stamped with the tick on which it was applied."""

    tick: int
    car: int
    kind: CommandKind
    value: str = ""

    def to_json(self) -> list[Any]:
        return [self.tick, self.car, self.kind.value, self.value]

    @classmethod
    def from_json(cls, raw: list[Any]) -> Decision:
        return cls(int(raw[0]), int(raw[1]), CommandKind(raw[2]), str(raw[3]))


class Entry(BaseModel):
    """One car on the grid, with ratings already adjusted for upgrades, morale and setup."""

    model_config = ConfigDict(extra="forbid")

    driver_id: str
    driver: str
    code: str
    number: int
    team_id: str
    team: str
    color: str
    power: float
    aero: float
    reliability: float
    pit_crew: float
    pace: float
    consistency: float
    tyre_management: float
    aggression: float
    wet_skill: float
    racecraft: float
    setup: float = 0.0  # s/lap gained from practice work
    compound: Compound | None = None  # None: the strategist decides
    wear: float = 0.0  # starting tyre wear (challenges start mid-race)
    gap: float | None = None  # seconds behind the leader at the start; None = standing grid
    fuel_factor: float = 1.0
    dnf_risk: float | None = Field(default=None, ge=0, le=0.95)  # overrides reliability: chance to retire
    form_noise: float | None = Field(default=None, ge=0)  # s/lap, overrides how much a driver's day varies

    @classmethod
    def build(cls, driver: DriverSpec, team: TeamSpec, **extra: Any) -> Entry:
        base: dict[str, Any] = {
            "driver_id": driver.id, "driver": driver.name, "code": driver.code, "number": driver.number,
            "team_id": team.id, "team": team.name, "color": team.color,
            "power": team.power, "aero": team.aero, "reliability": team.reliability, "pit_crew": team.pit_crew,
            "pace": driver.pace, "consistency": driver.consistency, "tyre_management": driver.tyre_management,
            "aggression": driver.aggression, "wet_skill": driver.wet_skill, "racecraft": driver.racecraft,
        }  # fmt: skip
        return cls(**{**base, **extra})


class FrontSpec(BaseModel):
    """An explicit rain front, in seconds from the start."""

    start: float
    duration: float = Field(gt=0)
    peak: float = Field(ge=0, le=1)
    lag: tuple[float, float, float] = (0.0, 20.0, 40.0)


class RaceConfig(BaseModel):
    """Everything (besides the decisions) needed to reproduce a race exactly."""

    model_config = ConfigDict(extra="forbid")

    track: TrackSpec
    entries: list[Entry] = Field(min_length=2)  # in grid order
    seed: int
    laps: int = Field(ge=3)
    controlled: list[int] = []  # indices into entries, run by a human
    weather: str = "random"
    fronts: list[FrontSpec] | None = None
    difficulty: float = Field(default=0.7, ge=0, le=1)  # AI strategist skill
    dt: float = Field(default=0.25, gt=0, le=5)
    incidents: float = Field(default=1.0, ge=0, le=5)  # incident frequency multiplier
    title: str = ""
    points: list[float] | None = None  # scoring table; None = the Meridian Open Series table
    fastest_lap_points: float = 1.0

    @model_validator(mode="after")
    def _check(self) -> RaceConfig:
        if any(not 0 <= i < len(self.entries) for i in self.controlled):
            raise ValueError("controlled car index out of range")
        ids = [e.driver_id for e in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate driver in entries")
        return self


def default_entries(grid: GridSpec) -> list[Entry]:
    """The full field in championship-form order (used when there was no qualifying)."""
    entries = [Entry.build(d, grid.team(d.team)) for d in grid.drivers]
    return sorted(entries, key=lambda e: -(e.power + e.aero + 0.9 * e.pace))


@dataclass(slots=True, frozen=True)
class PitStop:
    lap: int
    time: float
    old: Compound
    new: Compound
    stationary: float


@dataclass(slots=True)
class Car:
    index: int
    entry: Entry
    tyre: TyreSet
    fuel: float
    rng: random.Random
    static: list[float]  # per-segment time offset versus the reference car, seconds
    noise: float
    management: float
    h_mech: float  # hazards per lap
    h_error: float
    h_limits: float
    status: Status = Status.RUNNING
    lap: int = 0  # completed laps
    seg: int = 0
    enter: float = 0.0
    exit: float = 0.0
    times: list[float] = field(default_factory=list)  # crossing time of every segment boundary
    lap_start: float = 0.0
    lap_times: list[float] = field(default_factory=list)
    positions: list[int] = field(default_factory=list)  # position at the end of each lap
    compounds: list[Compound] = field(default_factory=list)  # compound used on each lap
    sectors: list[float] = field(default_factory=list)
    last_sectors: list[float] = field(default_factory=list)
    best_lap: float = float("inf")
    battery: float = 0.8
    engine: EngineMode = EngineMode.STANDARD
    fuel_mode: FuelMode = FuelMode.NORMAL
    instruction: Instruction = Instruction.NEUTRAL
    pit_request: Compound | None = None
    pitting: bool = False
    stops: list[PitStop] = field(default_factory=list)
    used: set[Compound] = field(default_factory=set)
    warnings: int = 0
    pending: list[float] = field(default_factory=list)  # unserved time penalties
    penalty_total: float = 0.0
    damage: float = 0.0  # s/lap
    delay: float = 0.0  # one-off seconds to lose in the next segment
    following: float = 99.0  # seconds to the car just ahead at the last boundary
    loss: float = 0.0  # current s/lap versus the reference, traffic excluded
    lap_noise: float = 0.0
    finish_time: float | None = None
    out_reason: str = ""
    hold_lap: int = 0  # under a red flag: stop at the line once this many laps are complete
    cliff_called: bool = False
    low_fuel_called: bool = False

    @property
    def count(self) -> int:
        """Segment boundaries crossed: a monotonic progress measure."""
        return len(self.times)

    @property
    def active(self) -> bool:
        return self.status in (Status.RUNNING, Status.PIT, Status.HELD)

    @property
    def last_lap(self) -> float | None:
        return self.lap_times[-1] if self.lap_times else None


@dataclass(slots=True, frozen=True)
class ResultRow:
    position: int
    car: int
    driver_id: str
    driver: str
    code: str
    team_id: str
    team: str
    color: str
    grid: int
    laps: int
    time: float | None  # total race time incl. penalties, None if not classified
    gap: str
    best_lap: float | None
    stops: int
    status: str
    points: float = 0.0


def fmt_time(seconds: float | None) -> str:
    if seconds is None or seconds == float("inf"):
        return "--:--.---"
    minutes, rest = divmod(seconds, 60.0)
    if minutes >= 60:
        return f"{int(minutes // 60)}:{int(minutes % 60):02d}:{rest:06.3f}"
    return f"{int(minutes)}:{rest:06.3f}"
