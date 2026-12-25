"""Everything that goes into a career save file."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 3
RATINGS = ("pace", "consistency", "tyre_management", "aggression", "wet_skill", "racecraft")
PARTS = ("engine", "gearbox")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=False)


class DriverState(_Model):
    id: str
    name: str
    code: str
    number: int
    team: str = ""  # empty: free agent
    pace: float
    consistency: float
    tyre_management: float
    aggression: float
    wet_skill: float
    racecraft: float
    age: int
    potential: float = 85.0
    salary: float = 1.0  # millions per season
    contract: int = 1  # seasons left, including the current one
    morale: float = Field(default=65.0, ge=0, le=100)
    titles: int = 0
    wins: int = 0

    @property
    def rating(self) -> float:
        """Overall number shown on the market."""
        return (
            0.45 * self.pace
            + 0.15 * self.consistency
            + 0.12 * self.tyre_management
            + 0.08 * self.wet_skill
            + 0.20 * self.racecraft
        )


class PartState(_Model):
    """One component on one car."""

    used: int = 1  # units taken from this season's allocation
    age: int = 0  # race weekends on the current unit


class CarParts(_Model):
    engine: PartState = Field(default_factory=PartState)
    gearbox: PartState = Field(default_factory=PartState)

    def get(self, name: str) -> PartState:
        return self.engine if name == "engine" else self.gearbox


class Project(_Model):
    upgrade: str
    races_left: int


class Sponsor(_Model):
    name: str
    target: int  # best car must finish at least here
    base: float  # millions per race
    bonus: float  # millions when the target is met


class TeamState(_Model):
    id: str
    name: str
    code: str
    color: str
    power: float
    aero: float
    reliability: float
    pit_crew: float
    budget: float  # financial muscle, 0-100
    cash: float = 0.0
    spent: float = 0.0  # development spending this season, against the cap
    upgrades: list[str] = []
    projects: list[Project] = []
    parts: list[CarParts] = Field(default_factory=lambda: [CarParts(), CarParts()])
    sponsor: Sponsor | None = None


class ResultLine(_Model):
    driver: str
    team: str
    position: int
    grid: int
    points: float
    status: str = "Finished"


class RoundResult(_Model):
    track: str
    lines: list[ResultLine]
    fastest: str | None = None


class SeasonSummary(_Model):
    season: int
    driver_champion: str
    team_champion: str
    player_team_position: int
    player_points: float


class Weekend(_Model):
    """Progress through the current race weekend, so it can be saved between sessions."""

    stage: str = "practice"  # practice -> qualifying -> race
    knowledge: dict[str, float] = {}
    measured_life: dict[str, float] = {}
    setup_gain: dict[str, float] = {}
    quali_gain: dict[str, float] = {}
    log: list[str] = []
    grid: list[str] = []  # driver ids, pole first (before grid penalties)
    fresh_parts: list[str] = []  # "<driver id>:<part>" fitted this weekend


class Rules(_Model):
    """Regulations of the current season."""

    title: str = "Stable rules"
    text: str = "Nothing changes. Everybody complains anyway."
    budget_cap: float = 45.0
    allocation: int = 3  # engines and gearboxes per car per season


class Career(_Model):
    version: int = SCHEMA_VERSION
    name: str
    seed: int
    season: int = 1
    round: int = 0  # index of the next race
    team: str  # the player's team
    teams: list[TeamState]
    drivers: list[DriverState]
    calendar: list[str]
    results: list[RoundResult] = []
    history: list[SeasonSummary] = []
    news: list[str] = []
    rules: Rules = Field(default_factory=Rules)
    weekend: Weekend = Field(default_factory=Weekend)
    difficulty: float = 0.7
    offers_open: bool = False  # between seasons, while the driver market is open

    def team_state(self, team_id: str) -> TeamState:
        return next(t for t in self.teams if t.id == team_id)

    def driver(self, driver_id: str) -> DriverState:
        return next(d for d in self.drivers if d.id == driver_id)

    def team_drivers(self, team_id: str) -> list[DriverState]:
        return [d for d in self.drivers if d.team == team_id]

    @property
    def player(self) -> TeamState:
        return self.team_state(self.team)

    @property
    def season_over(self) -> bool:
        return self.round >= len(self.calendar)
