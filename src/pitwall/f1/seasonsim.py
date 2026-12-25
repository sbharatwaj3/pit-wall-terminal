"""Monte Carlo championships: thousands of possible seasons at once, in numpy.

Every simulated season carries its own idea of how good each car and driver currently is.
That idea starts from the model, drifts from race to race, and reacts to simulated results,
so a team that starts winning tends to keep winning. The size of the drift and of the
reaction is measured on past seasons (see ``calibrate.fit_dynamics``), not chosen by hand.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .features import History
from .net import StrengthNet
from .pl import sample_positions
from .points import rules_for
from .store import Entrant, Event

Array = NDArray[np.float64]
SPRINT_DNF = 0.35  # a sprint is about a third of the distance


@dataclass(slots=True, frozen=True)
class Dynamics:
    """How strengths move during a season (standard deviations in strength units)."""

    start_team: float = 0.35  # what the model does not know about each car before round 1
    start_driver: float = 0.20
    step_team: float = 0.10  # drift per race
    step_driver: float = 0.06
    momentum: float = 0.25  # strength gained per unit of surprise (1.0 = from last to first)


@dataclass(slots=True)
class RaceOutlook:
    """Win and podium chances for one future race, averaged over all simulated seasons."""

    event: Event
    drivers: list[str]
    win: Array
    podium: Array
    points: Array
    dnf: Array


@dataclass(slots=True)
class SeasonOdds:
    drivers: list[str]
    driver_team: list[str]
    teams: list[str]
    driver_points: Array  # sims, drivers
    team_points: Array  # sims, teams
    driver_place: NDArray[np.int64]
    team_place: NDArray[np.int64]
    races: list[RaceOutlook] = field(default_factory=list)

    def title(self) -> dict[str, float]:
        return dict(zip(self.drivers, (self.driver_place == 1).mean(axis=0).tolist(), strict=True))

    def team_title(self) -> dict[str, float]:
        return dict(zip(self.teams, (self.team_place == 1).mean(axis=0).tolist(), strict=True))

    def expected(self) -> dict[str, float]:
        return dict(zip(self.drivers, self.driver_points.mean(axis=0).tolist(), strict=True))

    def team_expected(self) -> dict[str, float]:
        return dict(zip(self.teams, self.team_points.mean(axis=0).tolist(), strict=True))

    def position_table(self) -> Array:
        """P(driver i finishes the season in place j); shape (drivers, places)."""
        n = len(self.drivers)
        return np.stack([(self.driver_place == j + 1).mean(axis=0) for j in range(n)], axis=1)


@dataclass(slots=True)
class Adjustments:
    """What-if edits, in model units. Keys are driver ids or team lineages."""

    strength: dict[str, float] = field(default_factory=dict)
    dnf: dict[str, float] = field(default_factory=dict)  # multiplies retirement risk


def apply_points(
    event: Event, last_round: int, driver_points: dict[str, float], team_points: dict[str, float], wins: dict[str, int]
) -> None:
    """Add a finished event to running totals (teams keyed by constructor id)."""
    rules = rules_for(event.season, event.round, last_round)
    for e in event.entrants:
        got = rules.race_points(e.classified, e.fastest_lap) + rules.sprint_points(e.sprint_position)
        driver_points[e.driver] = driver_points.get(e.driver, 0.0) + got
        team_points[e.team] = team_points.get(e.team, 0.0) + got
        wins[e.driver] = wins.get(e.driver, 0) + (e.classified == 1)


def _rank(points: Array, wins: Array, rng: np.random.Generator) -> NDArray[np.int64]:
    """Season places: points, then wins, then a coin toss for the deeper countback."""
    score = points + 1e-3 * wins + 1e-6 * rng.random(points.shape)
    order = np.argsort(-score, axis=1)
    place = np.empty(points.shape, dtype=np.int64)
    np.put_along_axis(place, order, np.arange(1, points.shape[1] + 1)[None, :].repeat(len(points), 0), axis=1)
    return place


def simulate(
    model: StrengthNet,
    history: History,
    remaining: list[Event],
    done: Iterable[Event] = (),
    sims: int = 10_000,
    seed: int = 0,
    dynamics: Dynamics | None = None,
    adjust: Adjustments | None = None,
    total_rounds: int | None = None,
    next_model: StrengthNet | None = None,
) -> SeasonOdds:
    """Play out the rest of a season ``sims`` times.

    ``history`` must hold everything up to the first remaining race. ``next_model`` (race-day
    mode) is used for that first race when its starting grid is already known.
    """
    dynamics = dynamics or Dynamics()
    adjust = adjust or Adjustments()
    rng = np.random.default_rng(seed)
    done = list(done)
    last = total_rounds or max([e.round for e in [*done, *remaining]], default=1)
    base_d: dict[str, float] = {}
    base_t: dict[str, float] = {}
    base_w: dict[str, int] = {}
    team_of: dict[str, str] = {}
    lineage_of: dict[str, str] = {}
    for event in done:
        apply_points(event, last, base_d, base_t, base_w)
    for event in [*done, *remaining]:
        for e in event.entrants:
            team_of[e.driver] = e.team
            lineage_of[e.driver] = e.lineage
            base_d.setdefault(e.driver, 0.0)
            base_t.setdefault(e.team, 0.0)
    drivers, teams = sorted(base_d), sorted(base_t)
    di, ti = {d: i for i, d in enumerate(drivers)}, {t: i for i, t in enumerate(teams)}
    lineages = sorted(set(lineage_of.values()))
    li = {x: i for i, x in enumerate(lineages)}
    pts_d = np.tile(np.array([base_d[d] for d in drivers]), (sims, 1))
    pts_t = np.tile(np.array([base_t[t] for t in teams]), (sims, 1))
    wins_d = np.tile(np.array([float(base_w.get(d, 0)) for d in drivers]), (sims, 1))
    wins_t = np.zeros_like(pts_t)
    # uncertainty about the starting level fades once the season has shown its hand
    fade = 1.0 / np.sqrt(1.0 + len(done) / 3.0)
    car = rng.normal(0.0, dynamics.start_team * fade, (sims, len(lineages)))
    hand = rng.normal(0.0, dynamics.start_driver * fade, (sims, len(drivers)))
    races = []
    rows = np.arange(sims)
    for k, event in enumerate(remaining):
        use_next = k == 0 and next_model is not None and any(e.grid for e in event.entrants)
        net = next_model if use_next and next_model is not None else model
        race = history.rows(event, use_next, last)
        pred = net.predict(race)
        d_idx = np.array([di[e.driver] for e in race.entrants])
        l_idx = np.array([li[e.lineage] for e in race.entrants])
        t_idx = np.array([ti[e.team] for e in race.entrants])
        bump = np.array(
            [adjust.strength.get(e.driver, 0.0) + adjust.strength.get(e.lineage, 0.0) for e in race.entrants]
        )
        risk = np.array([adjust.dnf.get(e.driver, 1.0) * adjust.dnf.get(e.lineage, 1.0) for e in race.entrants])
        dnf = np.clip(pred.dnf * risk, 0.0, 0.95)
        # once the grid is known most of the hidden form is already visible in it
        hidden = 0.35 if use_next else 1.0
        strength = pred.strength + bump + hidden * (car[:, l_idx] + hand[:, d_idx])
        rules = rules_for(event.season, event.round, last)
        table = np.zeros(len(race.rows) + 1)
        table[1 : min(len(rules.race), len(race.rows)) + 1] = rules.race[: len(race.rows)]
        if event.sprint and rules.sprint:
            place, out = sample_positions(strength, dnf * SPRINT_DNF, sims, rng)
            sprint = np.zeros(len(race.rows) + 1)
            sprint[1 : min(len(rules.sprint), len(race.rows)) + 1] = rules.sprint[: len(race.rows)]
            got = np.where(out, 0.0, sprint[place])
            _add(pts_d, d_idx, got)
            _add(pts_t, t_idx, got)
        place, out = sample_positions(strength, dnf, sims, rng)
        got = np.where(out, 0.0, table[place])
        if rules.fastest_lap:
            # quick cars set quick laps, but anybody with fresh tyres near the end can
            lap = np.where(out, -np.inf, 0.6 * strength + rng.gumbel(size=strength.shape))
            holder = np.argmax(lap, axis=1)
            got[rows, holder] += rules.fastest_lap * (place[rows, holder] <= 10)
        _add(pts_d, d_idx, got)
        _add(pts_t, t_idx, got)
        won = ((place == 1) & ~out).astype(float)
        _add(wins_d, d_idx, won)
        _add(wins_t, t_idx, won)
        races.append(
            RaceOutlook(
                event, [e.driver for e in race.entrants], won.mean(0), ((place <= 3) & ~out).mean(0),
                ((place <= 10) & ~out).mean(0), dnf,
            )
        )  # fmt: skip
        # what the paddock learns from the result feeds into the next race
        n = max(place.shape[1] - 1, 1)
        expected = _expected_place(strength)
        surprise = np.where(out, 0.0, (expected - place) / n)
        _add(hand, d_idx, 0.5 * dynamics.momentum * surprise)
        share = np.zeros((sims, len(lineages)))
        _add(share, l_idx, surprise)
        size = np.maximum(np.bincount(l_idx, minlength=len(lineages)), 1)
        car += 0.5 * dynamics.momentum * share / size
        car += rng.normal(0.0, dynamics.step_team, car.shape)
        hand += rng.normal(0.0, dynamics.step_driver, hand.shape)
    return SeasonOdds(
        drivers,
        [team_of[d] for d in drivers],
        teams,
        pts_d,
        pts_t,
        _rank(pts_d, wins_d, rng),
        _rank(pts_t, wins_t, rng),
        races,
    )


def _add(target: Array, columns: NDArray[np.int64], values: Array) -> None:
    """target[:, columns] += values, with repeated columns allowed."""
    for j, c in enumerate(columns):
        target[:, c] += values[:, j]


def _expected_place(strength: Array) -> Array:
    """Mean finishing place implied by Plackett-Luce strengths: 1 + sum of P(rival beats me)."""
    p = np.exp(np.clip(strength - np.max(strength, axis=1, keepdims=True), -30, 0))
    beaten = p[:, None, :] / (p[:, None, :] + p[:, :, None])
    return np.asarray(1.0 + beaten.sum(axis=2) - 0.5)


def lineup(event: Event) -> list[Entrant]:
    """Entrants of an event with every trace of its result removed."""
    return [Entrant(e.driver, e.team, e.lineage) for e in event.entrants if e.outcome != "did not start"]


def blank(event: Event, entrants: list[Entrant]) -> Event:
    """A future version of an event, to be contested by ``entrants``."""
    fresh = [Entrant(e.driver, e.team, e.lineage) for e in entrants]
    return Event(event.season, event.round, event.name, event.circuit, event.date, event.sprint, fresh, laps=event.laps)
