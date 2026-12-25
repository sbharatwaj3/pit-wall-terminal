"""The interactive tutorial: a scripted coach riding along in a real race."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .session import RaceView
from .sim.fuel import EngineMode, FuelMode
from .sim.loader import builtin_grid, track_specs
from .sim.models import EventKind, Flag, Instruction, RaceConfig, default_entries

TEAM = "halcyon"


@dataclass(slots=True, frozen=True)
class Step:
    text: str
    done: Callable[[RaceView, dict[str, object]], bool]


def _car(view: RaceView) -> int:
    return view.selected[0]


def _any_event(view: RaceView, kind: EventKind) -> bool:
    mine = view.session.crews[0]
    return any(e.kind is kind and e.car in mine for e in view.race.events if e.time <= view.race.time)


STEPS: tuple[Step, ...] = (
    Step(
        "Welcome to the pit wall! The tower on the left shows the order, the map shows the cars. "
        "Yours are marked A and B. Press SPACE to pause.",
        lambda v, m: v.paused,
    ),
    Step("Good. Nothing moves while you think. Press SPACE again to continue.", lambda v, m: not v.paused),
    Step("Keys 1 to 4 set the speed: 1x, 2x, 4x, 16x. Press 3 for 4x.", lambda v, m: v.speed == 4),
    Step(
        "The bright panel is the car you are talking to. Press TAB to switch to the other one.",
        lambda v, m: _car(v) != m.setdefault("car", _car(v)),
    ),
    Step(
        "Press E to change the engine mode until the panel says PUSH. Faster, but hard on the engine and the fuel.",
        lambda v, m: v.race.cars[_car(v)].engine is EngineMode.PUSH,
    ),
    Step(
        "The +/- laps figure next to the fuel is your margin. Press F until the panel says SAVE.",
        lambda v, m: v.race.cars[_car(v)].fuel_mode is FuelMode.SAVE,
    ),
    Step(
        "Orders for the driver: U push, D defend, N neutral, T let the team-mate by. Press U.",
        lambda v, m: v.race.cars[_car(v)].instruction is Instruction.PUSH,
    ),
    Step(
        "Now the clever bit. Press V to swap the map for the strategy predictor.",
        lambda v, m: v.view == "strategy" or v.predicted,
    ),
    Step(
        "It plays out the rest of the race many times per strategy: average finish, likely range, chance of points. "
        "Press R for a fresh weather radar.",
        lambda v, m: v.race.precise_forecast,
    ),
    Step(
        "Tyres past 80% wear fall off a cliff, and a dry race needs two different dry compounds. "
        "Call a stop: press P, then S, M or H.",
        lambda v, m: v.race.cars[_car(v)].pit_request is not None or _any_event(v, EventKind.PIT_IN),
    ),
    Step(
        "The car comes in at the end of this lap. Watch it drop down the tower and climb back.",
        lambda v, m: _any_event(v, EventKind.PIT_OUT),
    ),
    Step(
        "That's everything. Bring your other car in as well, or press A to let an AI strategist look after it. "
        "END skips to the flag. Press ? for help at any time.",
        lambda v, m: v.race.flag is Flag.CHEQUERED,
    ),
)


class TutorialCoach:
    """Shows one step at a time and moves on when the player has done it."""

    def __init__(self) -> None:
        self.step = 0
        self.memory: dict[str, object] = {}

    @property
    def finished(self) -> bool:
        return self.step >= len(STEPS)

    def text(self, view: RaceView) -> str:
        if not self.finished and STEPS[self.step].done(view, self.memory):
            self.step += 1
        if self.finished:
            return "Chequered flag! You are ready for the real thing."
        return f"[{self.step + 1}/{len(STEPS)}] {STEPS[self.step].text}"


def tutorial_config() -> RaceConfig:
    """A short, dry, incident-free race."""
    entries = default_entries(builtin_grid())
    return RaceConfig(
        track=track_specs(include_user=False)["meridian_park"],
        entries=entries,
        seed=42,
        laps=14,
        controlled=[i for i, e in enumerate(entries) if e.team_id == TEAM],
        weather="dry",
        difficulty=0.3,
        incidents=0.0,
        title="Tutorial",
    )
