"""Validated static data: tracks, teams and drivers as they appear in the TOML files."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Rating = Annotated[float, Field(ge=0, le=100)]
Fraction = Annotated[float, Field(ge=0, le=1)]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ClimateSpec(_Spec):
    air_temp: float = Field(ge=-10, le=50)
    track_temp: float = Field(ge=-5, le=70)
    rain_chance: Fraction
    night: bool = False


class ZoneSpec(_Spec):
    """An overtake-assist zone. ``end < start`` means the zone wraps past the line."""

    start: Fraction
    end: Fraction


class LayoutSpec(_Spec):
    points: list[tuple[float, float]] = Field(min_length=6)
    corner_names: list[str] = []


class TrackSpec(_Spec):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str = Field(min_length=3)
    location: str
    style: str
    description: str = ""
    round: int = Field(default=99, ge=1)
    length_km: float = Field(ge=1.5, le=12)
    laps: int = Field(ge=5, le=120)
    pit_loss_s: float = Field(ge=8, le=45)
    abrasion: float = Field(ge=0.3, le=2.0)
    grip: float = Field(default=1.0, ge=0.3, le=1.5)
    overtaking: Fraction
    evolution: Fraction
    sector_splits: tuple[Fraction, Fraction]
    climate: ClimateSpec
    overtake_zones: list[ZoneSpec] = []
    layout: LayoutSpec

    def __hash__(self) -> int:
        return hash((self.id, self.length_km, self.laps, tuple(self.layout.points)))

    @field_validator("sector_splits")
    @classmethod
    def _ordered(cls, value: tuple[float, float]) -> tuple[float, float]:
        if not 0.1 <= value[0] < value[1] <= 0.9 or value[1] - value[0] < 0.1:
            raise ValueError("sector_splits must be increasing and leave room for three sectors")
        return value


class TeamSpec(_Spec):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    code: str = Field(min_length=3, max_length=3)
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")
    power: Rating
    aero: Rating
    reliability: Rating
    pit_crew: Rating
    budget: float = Field(gt=0)
    motto: str = ""


class DriverSpec(_Spec):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    code: str = Field(min_length=3, max_length=3)
    number: int = Field(ge=1, le=99)
    team: str
    pace: Rating
    consistency: Rating
    tyre_management: Rating
    aggression: Rating
    wet_skill: Rating
    racecraft: Rating
    age: int = Field(default=25, ge=16, le=60)


class GridSpec(_Spec):
    series: str
    teams: list[TeamSpec]
    drivers: list[DriverSpec]
    reserves: list[DriverSpec] = []

    @model_validator(mode="after")
    def _consistent(self) -> GridSpec:
        team_ids = [t.id for t in self.teams]
        if len(set(team_ids)) != len(team_ids):
            raise ValueError("duplicate team id")
        people = self.drivers + self.reserves
        for attr in ("id", "code", "number"):
            values = [getattr(d, attr) for d in people]
            if len(set(values)) != len(values):
                raise ValueError(f"duplicate driver {attr}")
        for team in team_ids:
            seats = sum(d.team == team for d in self.drivers)
            if seats != 2:
                raise ValueError(f"team {team!r} needs exactly 2 drivers, found {seats}")
        unknown = {d.team for d in self.drivers} - set(team_ids)
        if unknown:
            raise ValueError(f"drivers reference unknown teams: {sorted(unknown)}")
        return self

    def team(self, team_id: str) -> TeamSpec:
        return next(t for t in self.teams if t.id == team_id)

    def team_drivers(self, team_id: str) -> list[DriverSpec]:
        return [d for d in self.drivers if d.team == team_id]
