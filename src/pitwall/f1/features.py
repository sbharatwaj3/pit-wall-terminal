"""Feature building. One forward pass through history; nothing can see its own future.

``History`` holds everything known *before* the next race. ``rows()`` reads it, ``update()``
feeds it one finished race. Because rows are always produced before the update, leakage is
impossible by construction, and the tests check it by rewriting the future.
"""

from __future__ import annotations

import math
import tomllib
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from ..sim.loader import DATA_DIR
from .points import rules_for
from .store import DriverInfo, Entrant, Event

Array = NDArray[np.float64]
RESETS = (2014, 2017, 2022, 2026)
UNKNOWN = "<unknown>"

NUMERIC = (
    # driver form
    "d_finish", "d_quali", "d_quali_gap", "d_points", "d_dnf", "d_mate_quali", "d_mate_race", "d_finish_fast",
    "d_season_points", "d_elo", "d_starts", "d_age", "d_rookie", "d_win_rate", "d_circuit", "d_gain",
    # team form
    "t_finish", "t_quali", "t_quali_gap", "t_points", "t_dnf", "t_quali_fast", "t_season_points", "t_elo",
    "t_last_season", "t_new", "d_moved",
    # opposition inside the garage
    "mate_elo", "mate_quali",
    # context
    "round_share", "since_reset", "reset_year", "era_2014", "era_2017", "era_2022", "era_2026", "sprint",
    "c_street", "c_length", "c_corners", "c_passing", "c_attrition", "c_wet", "c_safety",
)  # fmt: skip
GRID_NUMERIC = ("grid", "grid_front", "grid_quali_gap", "grid_drop", "pit_start")
ALL_NUMERIC = NUMERIC + GRID_NUMERIC


@lru_cache(maxsize=1)
def circuit_traits() -> dict[str, tuple[float, float, float]]:
    """circuit id -> (street, length km, corners)"""
    raw = tomllib.loads((DATA_DIR / "f1_circuits.toml").read_text(encoding="utf-8"))
    return {k: (float(v["street"]), float(v["length_km"]), float(v["corners"])) for k, v in raw.items()}


@dataclass(slots=True)
class Ewm:
    """Exponentially weighted mean that starts from a prior worth ``weight`` observations."""

    value: float
    weight: float = 1.0
    decay: float = 0.85

    def add(self, x: float) -> None:
        self.weight = self.weight * self.decay + 1.0
        self.value += (x - self.value) / self.weight


@dataclass(slots=True)
class DriverState:
    finish: Ewm
    finish_fast: Ewm
    quali: Ewm
    quali_gap: Ewm
    points: Ewm
    dnf: Ewm
    mate_quali: Ewm
    mate_race: Ewm
    gain: Ewm
    elo: float = 0.0
    starts: int = 0
    wins: int = 0
    team: str = ""
    circuits: dict[str, Ewm] = field(default_factory=dict)


@dataclass(slots=True)
class TeamState:
    finish: Ewm
    quali: Ewm
    quali_fast: Ewm
    quali_gap: Ewm
    points: Ewm
    dnf: Ewm
    elo: float = 0.0
    last_season: float = 0.7
    races: int = 0


@dataclass(slots=True)
class CircuitState:
    passing: Ewm = field(default_factory=lambda: Ewm(0.30, 3.0, 0.9))
    attrition: Ewm = field(default_factory=lambda: Ewm(0.16, 4.0, 0.9))
    wet: Ewm = field(default_factory=lambda: Ewm(0.12, 4.0, 0.95))
    safety: Ewm = field(default_factory=lambda: Ewm(0.55, 3.0, 0.95))


@dataclass(slots=True)
class Row:
    """Inputs for one entrant. ``x`` follows ALL_NUMERIC; grid columns are 0 in pre-weekend mode."""

    driver: str
    lineage: str
    circuit: str
    x: Array


@dataclass(slots=True)
class RaceRows:
    """Everything needed to predict (and later to score) one race."""

    event: Event
    rows: list[Row]
    has_grid: bool

    entrants: list[Entrant]  # same order as rows: by driver id, so row order can never hint at the result

    def matrix(self) -> Array:
        return np.stack([r.x for r in self.rows])


def _new_driver() -> DriverState:
    return DriverState(
        finish=Ewm(0.72, 2.0),
        finish_fast=Ewm(0.72, 1.0, 0.6),
        quali=Ewm(0.75, 2.0),
        quali_gap=Ewm(0.025, 2.0),
        points=Ewm(0.01, 2.0),
        dnf=Ewm(0.17, 6.0, 0.93),
        mate_quali=Ewm(0.0, 3.0, 0.92),
        mate_race=Ewm(0.0, 3.0, 0.92),
        gain=Ewm(0.0, 5.0, 0.92),
        elo=-0.25,
    )


def _new_team() -> TeamState:
    return TeamState(
        finish=Ewm(0.75, 2.0),
        quali=Ewm(0.80, 2.0),
        quali_fast=Ewm(0.80, 1.0, 0.6),
        quali_gap=Ewm(0.03, 2.0),
        points=Ewm(0.02, 2.0),
        dnf=Ewm(0.17, 8.0, 0.94),
    )


def _scaled(position: int, size: int) -> float:
    """1st -> 0, last -> 1, whatever the grid size."""
    return (position - 1) / max(size - 1, 1)


class History:
    """State of the championship world just before the next race."""

    ELO_K = 0.09  # per rival, on a scale where strengths are log-odds

    def __init__(self, info: dict[str, DriverInfo] | None = None) -> None:
        self.info = info or {}
        self.drivers: dict[str, DriverState] = defaultdict(_new_driver)
        self.teams: dict[str, TeamState] = defaultdict(_new_team)
        self.circuits: dict[str, CircuitState] = defaultdict(CircuitState)
        self.season = 0
        self.season_driver: dict[str, float] = defaultdict(float)
        self.season_team: dict[str, float] = defaultdict(float)
        self.races_this_season = 0
        self.last_order: list[str] = []

    # -- reading ------------------------------------------------------------------------
    def begin_season(self, season: int) -> None:
        """Roll over to a new championship year: points reset, form persists but loosens."""
        if season == self.season:
            return
        if self.season:
            table = sorted(self.season_team, key=lambda t: -self.season_team[t])
            for i, team in enumerate(table):
                self.teams[team].last_season = _scaled(i + 1, len(table))
        shake = 0.5 if season in RESETS else 0.8
        for state in self.teams.values():
            state.elo *= shake
            for e in (state.finish, state.quali, state.quali_fast, state.quali_gap, state.points):
                e.weight = min(e.weight, 2.0 if season in RESETS else 4.0)  # let the new car show itself quickly
        self.season = season
        self.season_driver.clear()
        self.season_team.clear()
        self.races_this_season = 0

    def rows(self, event: Event, use_grid: bool, rounds: int | None = None) -> RaceRows:
        """Features for every starter, using only what is known before lights out."""
        self.begin_season(event.season)
        # non-starters are known to be missing by the time the lights go out
        entrants = sorted((e for e in event.entrants if e.outcome != "did not start"), key=lambda e: e.driver)
        size = max(len(entrants), 2)
        circuit = self.circuits.get(event.circuit) or CircuitState()
        street, length, corners = circuit_traits().get(event.circuit, (0.0, 5.2, 16.0))
        era = max((r for r in RESETS if r <= event.season), default=2009)
        top_team = max(self.season_team.values(), default=0.0) or 1.0
        top_driver = max(self.season_driver.values(), default=0.0) or 1.0
        context = [
            event.round / max(rounds or 21, 1),
            min(event.season - era, 5) / 5.0,
            float(event.season in RESETS),
            float(era == 2014),
            float(era == 2017),
            float(era == 2022),
            float(era == 2026),
            float(event.sprint),
            street,
            (length - 5.2) / 0.9,
            (corners - 16.0) / 4.0,
            circuit.passing.value * 3.0,
            circuit.attrition.value * 5.0,
            circuit.wet.value,
            circuit.safety.value,
        ]
        out = []
        by_team: dict[str, list[Entrant]] = defaultdict(list)
        for e in entrants:
            by_team[e.lineage].append(e)
        for e in entrants:
            d = self.drivers.get(e.driver) or _new_driver()
            t = self.teams.get(e.lineage) or _new_team()
            mates = [m for m in by_team[e.lineage] if m.driver != e.driver]
            mate = (self.drivers.get(mates[0].driver) or _new_driver()) if mates else d
            born = self.info[e.driver].born if e.driver in self.info else "1995-01-01"
            age = (date.fromisoformat(event.date) - date.fromisoformat(born)).days / 365.25
            here = d.circuits.get(event.circuit)
            x = [
                d.finish.value,
                d.quali.value,
                d.quali_gap.value * 40.0,
                d.points.value * 5.0,
                d.dnf.value * 4.0,
                d.mate_quali.value,
                d.mate_race.value,
                d.finish_fast.value,
                self.season_driver.get(e.driver, 0.0) / top_driver,
                d.elo,
                math.log1p(d.starts) / 3.0,
                (age - 28.0) / 6.0,
                float(d.starts < 5),
                d.wins / max(d.starts, 10),
                here.value if here else 0.0,
                d.gain.value * 3.0,
                t.finish.value,
                t.quali.value,
                t.quali_gap.value * 40.0,
                t.points.value * 5.0,
                t.dnf.value * 4.0,
                t.quali_fast.value,
                self.season_team.get(e.lineage, 0.0) / top_team if self.races_this_season else 1.0 - t.last_season,
                t.elo,
                t.last_season,
                float(t.races < 20),
                float(d.team != e.lineage and d.starts > 0),
                mate.elo,
                mate.quali.value,
                *context,
            ]
            grid = [0.0] * len(GRID_NUMERIC)
            if use_grid:
                pit = e.grid is None or e.grid <= 0
                slot = size if pit or e.grid is None else e.grid
                quali = e.quali or slot
                grid = [
                    _scaled(slot, size),
                    math.log(slot) / 3.0,
                    min(e.quali_gap if e.quali_gap is not None else 0.05, 0.07) * 40.0,
                    max(-1.0, min(1.0, (slot - quali) / 10.0)),
                    float(pit),
                ]
            out.append(Row(e.driver, e.lineage, event.circuit, np.array(x + grid)))
        return RaceRows(event, out, use_grid, entrants)

    # -- learning -----------------------------------------------------------------------
    def update(self, event: Event) -> None:
        """Absorb a finished race."""
        self.begin_season(event.season)
        runners = [e for e in event.entrants if e.started]
        size = max(len(runners), 2)
        win_points = rules_for(event.season).race[0]
        finishers = sorted((e for e in runners if e.classified is not None), key=lambda e: e.classified or 0)
        self._rate(finishers, race=True)
        qualified = sorted((e for e in event.entrants if e.quali), key=lambda e: e.quali or 0)
        self._rate(qualified, race=False)
        by_team: dict[str, list[Entrant]] = defaultdict(list)
        for e in runners:
            by_team[e.lineage].append(e)
        moved = []
        for e in runners:
            d, t = self.drivers[e.driver], self.teams[e.lineage]
            retired = float(e.retired)
            d.dnf.add(retired)
            t.dnf.add(retired)
            share = e.points / win_points
            d.points.add(share)
            t.points.add(share)
            if e.classified is not None:
                place = _scaled(e.classified, size)
                d.finish.add(place)
                d.finish_fast.add(place)
                t.finish.add(place)
                if e.grid:
                    delta = (e.grid - e.classified) / size
                    d.gain.add(delta)
                    moved.append(abs(delta))
                before = d.finish.value
                d.circuits.setdefault(event.circuit, Ewm(0.0, 3.0, 0.9)).add(before - place)
            if e.quali is not None:
                place = _scaled(e.quali, size)
                d.quali.add(place)
                t.quali.add(place)
                t.quali_fast.add(place)
            if e.quali_gap is not None:
                gap = min(e.quali_gap, 0.07)
                d.quali_gap.add(gap)
                t.quali_gap.add(gap)
            for m in by_team[e.lineage]:
                if m.driver == e.driver:
                    continue
                if e.quali and m.quali:
                    d.mate_quali.add(1.0 if e.quali < m.quali else -1.0)
                if e.classified and m.classified:
                    d.mate_race.add(1.0 if e.classified < m.classified else -1.0)
            d.starts += 1
            d.wins += e.classified == 1
            d.team = e.lineage
            t.races += 1
            self.season_driver[e.driver] += e.points + e.sprint_points
            self.season_team[e.lineage] += e.points + e.sprint_points
        c = self.circuits[event.circuit]
        if moved:
            c.passing.add(sum(moved) / len(moved))
        c.attrition.add(sum(e.retired for e in runners) / size)
        if event.wet is not None:
            c.wet.add(float(event.wet))
        if event.safety_car is not None:
            c.safety.add(float(event.safety_car))
        self.last_order = [e.driver for e in sorted(runners, key=lambda e: e.position or 99)]
        self.races_this_season += 1

    def _rate(self, order: list[Entrant], race: bool) -> None:
        """Elo against the whole field, shared between driver and car."""
        if len(order) < 2:
            return
        strength = np.array([self.drivers[e.driver].elo + self.teams[e.lineage].elo for e in order])
        beat = 1.0 / (1.0 + np.exp(strength[None, :] - strength[:, None]))  # P(row beats column)
        n = len(order)
        actual = np.triu(np.ones((n, n)), 1)
        surprise = (actual - beat).sum(axis=1) + 0.5  # the diagonal contributes 0.5
        k = self.ELO_K * (1.0 if race else 0.8)
        for e, s in zip(order, surprise, strict=True):
            self.drivers[e.driver].elo += k * float(s) * 0.35
            self.teams[e.lineage].elo += k * float(s) * 0.40


def build(
    events: list[Event], info: dict[str, DriverInfo], use_grid: bool, history: History | None = None
) -> tuple[list[RaceRows], History]:
    """Features for each finished race in order. Returns them with the final state."""
    history = history or History(info)
    rounds = {e.season: 0 for e in events}
    for e in events:
        rounds[e.season] = max(rounds[e.season], e.round)
    out = []
    for e in events:
        if not e.done:
            continue
        out.append(history.rows(e, use_grid, rounds[e.season]))
        history.update(e)
    return out, history
