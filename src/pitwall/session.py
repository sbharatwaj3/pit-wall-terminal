"""What a race screen needs to know about the race it is showing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from .replay import ReplayPlayer
from .sim.engine import Race
from .sim.models import RaceConfig
from .sim.tyres import Compound

BADGES = "ABCD"


class Coach(Protocol):
    """Anything that talks to the player during a race (tutorial, challenge objectives)."""

    def text(self, view: RaceView) -> str: ...


class RaceView(Protocol):
    """The parts of the race screen a coach may look at."""

    @property
    def race(self) -> Race: ...
    @property
    def session(self) -> RaceSession: ...

    paused: bool
    speed: int
    view: str
    selected: list[int]
    predicted: bool


@dataclass
class RaceSession:
    """A race plus who is in charge of what."""

    race: Race
    crews: list[list[int]]  # car indices per human strategist (one or two crews)
    names: list[str] = field(default_factory=lambda: ["Player 1", "Player 2"])
    tyre_bias: dict[Compound, float] = field(default_factory=dict)
    coach: Coach | None = None
    replay: ReplayPlayer | None = None
    on_done: Callable[[Race], None] | None = None  # called once when the player leaves a finished race
    note: str = ""
    speed: int | None = None  # starting speed; None = the player's setting

    @classmethod
    def from_config(cls, config: RaceConfig, crews: list[list[int]] | None = None) -> RaceSession:
        return cls(Race(config), crews if crews is not None else [list(config.controlled)])

    @property
    def badges(self) -> dict[int, str]:
        cars = [i for crew in self.crews for i in crew]
        return {car: BADGES[n] for n, car in enumerate(cars)}

    @property
    def two_player(self) -> bool:
        return len(self.crews) > 1
