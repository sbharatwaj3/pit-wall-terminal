"""Championship points rules from 2010 onwards, including the awkward exceptions."""

from __future__ import annotations

from dataclasses import dataclass

RACE = (25.0, 18.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 1.0)
SPRINT_2021 = (3.0, 2.0, 1.0)
SPRINT = (8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0)
FASTEST_LAP_YEARS = range(2019, 2025)

# Races stopped so early that a reduced table applied: (season, round) -> table.
REDUCED: dict[tuple[int, int], tuple[float, ...]] = {
    (2021, 12): tuple(p / 2 for p in RACE),  # Spa, two laps behind the safety car: half points, no fastest-lap point
}

# Points the stewards added to or removed from a *constructor's* total, outside any race result.
CONSTRUCTOR_ADJUSTMENTS: dict[tuple[int, str], tuple[float, str]] = {
    (2020, "racing_point"): (-15.0, "brake duct ruling"),
}


@dataclass(frozen=True, slots=True)
class Rules:
    """Points that one Grand Prix weekend hands out."""

    race: tuple[float, ...]
    sprint: tuple[float, ...]  # empty when the season had no sprints
    fastest_lap: float

    def race_points(self, position: int | None, fastest_lap: bool = False) -> float:
        """``position`` is None for anyone who was not classified."""
        if position is None or position < 1:
            return 0.0
        base = self.race[position - 1] if position <= len(self.race) else 0.0
        return base + (self.fastest_lap if fastest_lap and position <= 10 else 0.0)

    def sprint_points(self, position: int | None) -> float:
        if position is None or not 1 <= position <= len(self.sprint):
            return 0.0
        return self.sprint[position - 1]


def rules_for(season: int, round_: int | None = None, last_round: int | None = None) -> Rules:
    """Rules for a weekend. ``last_round`` is needed for the 2014 double-points finale."""
    if season < 2010:
        raise ValueError("points rules are only defined from 2010 onwards")
    sprint = SPRINT if season >= 2022 else SPRINT_2021 if season == 2021 else ()
    fastest = 1.0 if season in FASTEST_LAP_YEARS else 0.0
    race: tuple[float, ...] = RACE
    if round_ is not None and (season, round_) in REDUCED:
        return Rules(REDUCED[season, round_], sprint, 0.0)
    if season == 2014 and round_ is not None and round_ == last_round:
        race = tuple(2 * p for p in RACE)
    return Rules(race, sprint, fastest)
