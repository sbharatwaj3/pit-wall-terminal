"""Challenge mode: loading scenarios, building their races, judging the result."""

from __future__ import annotations

import json
import random
import tomllib
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .session import RaceView
from .settings import write_atomic
from .sim.engine import Race
from .sim.loader import DATA_DIR, builtin_grid, track_specs, user_dir
from .sim.models import FrontSpec, RaceConfig, default_entries
from .sim.tyres import Compound

MEDALS = ("gold", "silver", "bronze")


class Challenge(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    title: str
    brief: str
    hint: str
    track: str
    team: str
    laps: int = Field(ge=5)
    seed: int
    positions: tuple[int, int]
    compound: Compound
    wear: float = 0.0
    field_compound: Compound | None = None  # None: same as the player
    field_wear: float = 0.0
    spread: float = 1.6  # seconds between cars at the start
    rivals: float = 0.8  # AI strategist skill
    fuel: float = 1.0  # share of the fuel really needed (player's cars)
    fronts: list[FrontSpec] = []
    goal: Literal["best", "both"] = "best"
    medals: tuple[int, int, int]

    def objective(self) -> str:
        who = "your best car" if self.goal == "best" else "both cars"
        return f"Gold: {who} in the top {self.medals[0]}  (silver {self.medals[1]}, bronze {self.medals[2]})"


@lru_cache(maxsize=1)
def load_challenges() -> tuple[Challenge, ...]:
    data = tomllib.loads((DATA_DIR / "challenges.toml").read_text(encoding="utf-8"))
    return tuple(Challenge.model_validate(c) for c in data["challenges"])


def challenge_config(c: Challenge) -> RaceConfig:
    """A race already in motion: the grid order, gaps, tyres and fuel come from the scenario."""
    rng = random.Random(c.seed)
    entries = default_entries(builtin_grid())
    mine = [e for e in entries if e.team_id == c.team]
    order = [e for e in entries if e.team_id != c.team]
    for position, e in sorted(zip(c.positions, mine, strict=True), key=lambda pair: pair[0]):
        order.insert(position - 1, e)
    cars = []
    gap = 0.0
    for i, e in enumerate(order):
        ours = e.team_id == c.team
        wear = c.wear if ours else max(0.0, c.field_wear + rng.uniform(-0.08, 0.08))
        compound = c.compound if ours else (c.field_compound or c.compound)
        cars.append(
            e.model_copy(
                update={"compound": compound, "wear": wear, "gap": gap, "fuel_factor": c.fuel if ours else 1.0}
            )
        )
        gap += c.spread * rng.uniform(0.6, 1.4) if i < len(order) - 1 else 0.0
    return RaceConfig(
        track=track_specs(include_user=False)[c.track],
        entries=cars,
        seed=c.seed,
        laps=c.laps,
        controlled=[i for i, e in enumerate(cars) if e.team_id == c.team],
        fronts=list(c.fronts),
        difficulty=c.rivals,
        incidents=0.35,
        title=f"Challenge: {c.title}",
    )


def judge(c: Challenge, race: Race) -> tuple[str | None, int]:
    """(medal or None, the position that was judged)."""
    places = [r.position if r.time is not None else 99 for r in race.classification() if r.team_id == c.team]
    place = min(places) if c.goal == "best" else max(places)
    for medal, needed in zip(MEDALS, c.medals, strict=True):
        if place <= needed:
            return medal, place
    return None, place


class ChallengeCoach:
    """Keeps the objective on screen."""

    def __init__(self, challenge: Challenge) -> None:
        self.challenge = challenge

    def text(self, view: RaceView) -> str:
        c = self.challenge
        who = "best car" if c.goal == "best" else "both cars"
        goal = f"{who}: gold P{c.medals[0]}, silver P{c.medals[1]}, bronze P{c.medals[2]}"
        return f"GOAL {goal}\n{c.hint if view.race.current_lap() <= 5 else c.brief}"


def load_medals() -> dict[str, str]:
    """Best medal per challenge id. A damaged file counts as no medals."""
    try:
        data = json.loads((user_dir() / "challenges.json").read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if v in MEDALS}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
        return {}


def store_medal(challenge_id: str, medal: str) -> None:
    """Remember a medal if it beats the previous one."""
    medals = load_medals()
    old = medals.get(challenge_id)
    if old is None or MEDALS.index(medal) < MEDALS.index(old):
        medals[challenge_id] = medal
        write_atomic(user_dir() / "challenges.json", json.dumps(medals, indent=2))
