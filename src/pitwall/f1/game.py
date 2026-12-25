"""Season Sim as a game: a saved championship you play forward race by race.

``SavedSeason`` is the whole save file. ``League`` adds the data and models and knows how to
predict, simulate, watch and record races. No user interface in here.
"""

from __future__ import annotations

import copy
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, ValidationError

from ..settings import write_atomic
from ..sim.engine import Race
from ..sim.loader import user_dir
from ..sim.models import RaceConfig
from .bridge import Names, circuit_facts, finished_event, race_config, track_spec
from .bundle import ModelSet, load_models
from .calibrate import replay_history
from .features import History, RaceRows
from .lineage import lineage
from .net import Prediction
from .pl import RaceOdds, odds, sample_positions
from .points import rules_for
from .seasonsim import SPRINT_DNF, Adjustments, SeasonOdds, blank, simulate
from .store import Entrant, Event, Store

SAVE_VERSION = 1
Mode = Literal["replay", "projection"]
# typical gap to pole by qualifying position, as a fraction of the lap (median of 2018-2026)
QUALI_GAPS = (0.0, 0.0006, 0.0016, 0.0027, 0.0041, 0.0048, 0.0060, 0.0065, 0.0070, 0.0072, 0.0088, 0.0094, 0.0101,
              0.0115, 0.0116, 0.0143, 0.0159, 0.0189, 0.0220, 0.0265, 0.0333, 0.0393)  # fmt: skip


class GameError(Exception):
    """Something the player asked for is impossible (message is fit for display)."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Seat(_Model):
    driver: str
    team: str


class CalendarItem(_Model):
    name: str
    circuit: str
    date: str
    sprint: bool = False


class Line(_Model):
    """One car's weekend in a finished event."""

    driver: str
    team: str
    grid: int
    quali: int | None = None
    quali_gap: float | None = None
    position: int
    classified: int | None
    outcome: str
    fastest_lap: bool = False
    sprint_position: int | None = None


class Played(_Model):
    """A finished event inside the save."""

    how: Literal["real", "quick", "watched", "played"]
    item: CalendarItem
    lines: list[Line]
    # what the model expected before the start: driver -> chance
    win: dict[str, float] = {}
    podium: dict[str, float] = {}
    expected: dict[str, float] = {}  # driver -> expected finishing place
    my_points: float | None = None
    my_expected: float | None = None
    ai_points: float | None = None  # the same race with an AI on our pit wall


class OddsPoint(_Model):
    """Title odds at one moment of the season."""

    after: int  # rounds completed
    drivers: dict[str, float]
    teams: dict[str, float]


class PastSeason(_Model):
    season: int
    champion: str
    team_champion: str
    events: list[Played]


class SavedSeason(_Model):
    version: int = SAVE_VERSION
    name: str
    mode: Mode
    season: int
    seed: int
    team: str | None = None  # the constructor the player follows and can run
    seats: list[Seat]
    calendar: list[CalendarItem]
    strength: dict[str, float] = {}  # what-if: driver id or team lineage -> strength bonus
    reliability: dict[str, float] = {}  # what-if: multiplies retirement risk
    real_grids: bool = True  # replays start from the real grid until the player changes the line-up
    played: list[Played] = []
    odds: list[OddsPoint] = []
    past: list[PastSeason] = []

    @property
    def round(self) -> int:
        """The next round, 1-based."""
        return len(self.played) + 1

    @property
    def over(self) -> bool:
        return len(self.played) >= len(self.calendar)

    @property
    def edited(self) -> bool:
        return bool(self.strength or self.reliability)


# -- saving ---------------------------------------------------------------------------------------------


def save_dir() -> Path:
    return user_dir() / "seasons"


def save_path(name: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "season"
    return save_dir() / f"{slug[:40]}.json"


def free_name(name: str) -> str:
    candidate, n = name, 2
    while save_path(candidate).exists():
        candidate = f"{name} {n}"
        n += 1
    return candidate


def save_season(game: SavedSeason) -> Path:
    path = save_path(game.name)
    write_atomic(path, game.model_dump_json(indent=1))
    return path


def load_season(path: Path) -> SavedSeason:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != SAVE_VERSION:
            raise GameError(f"{path.name} is not a version {SAVE_VERSION} season save")
        return SavedSeason.model_validate(data)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValidationError) as exc:
        raise GameError(f"{path.name} cannot be read: {type(exc).__name__}") from exc


@dataclass(slots=True, frozen=True)
class SaveInfo:
    path: Path
    label: str
    error: str = ""


def list_saves() -> list[SaveInfo]:
    out = []
    folder = save_dir()
    paths = sorted(folder.glob("*.json"), key=lambda p: -p.stat().st_mtime) if folder.is_dir() else []
    for path in paths:
        try:
            g = load_season(path)
            where = "finished" if g.over else f"round {g.round}/{len(g.calendar)}"
            out.append(SaveInfo(path, f"{g.name}: {g.season} {g.mode}, {where}"))
        except GameError as exc:
            out.append(SaveInfo(path, path.stem, str(exc)))
    return out


# -- converting between saves and events -------------------------------------------------------------------


def to_event(season: int, round_: int, last: int, played: Played) -> Event:
    rules = rules_for(season, round_, last)
    entrants = [
        Entrant(
            x.driver, x.team, lineage(x.team), x.grid, x.quali, x.quali_gap, x.position, x.classified, x.outcome,
            rules.race_points(x.classified, x.fastest_lap), x.sprint_position, rules.sprint_points(x.sprint_position),
            x.fastest_lap,
        )
        for x in played.lines
    ]  # fmt: skip
    i = played.item
    return Event(season, round_, i.name, i.circuit, i.date, i.sprint, entrants)


def to_lines(event: Event) -> list[Line]:
    return [
        Line(
            driver=e.driver, team=e.team, grid=e.grid or 0, quali=e.quali, quali_gap=e.quali_gap,
            position=e.position or len(event.entrants), classified=e.classified, outcome=e.outcome,
            fastest_lap=e.fastest_lap, sprint_position=e.sprint_position,
        )
        for e in event.entrants
    ]  # fmt: skip


@dataclass(slots=True)
class Weekend:
    """The next race, qualified and ready to start."""

    event: Event
    rows: RaceRows
    prediction: Prediction
    odds: RaceOdds
    real_grid: bool

    def chances(self) -> dict[str, tuple[float, float, float, float, float]]:
        """driver -> (win, podium, points, retirement, expected place)"""
        o = self.odds
        return {
            r.driver: (float(o.win[i]), float(o.podium[i]), float(o.points[i]), float(o.dnf[i]), float(o.expected[i]))
            for i, r in enumerate(self.rows.rows)
        }

    def expected_points(self, team: str) -> float:
        """Mean race points for a team under the model."""
        rng = np.random.default_rng(self.event.id)
        place, out = sample_positions(self.prediction.strength, self.prediction.dnf, 20_000, rng)
        rules = rules_for(self.event.season, self.event.round)
        table = np.zeros(len(self.rows.rows) + 1)
        table[1 : len(rules.race) + 1] = rules.race[: len(self.rows.rows)]
        got: NDArray[np.float64] = np.where(out, 0.0, table[place]).mean(axis=0)
        return float(sum(got[i] for i, e in enumerate(self.rows.entrants) if e.team == team))


@dataclass(slots=True, frozen=True)
class Standing:
    id: str
    points: float
    wins: int
    podiums: int


class League:
    """A save file brought to life."""

    def __init__(self, store: Store, game: SavedSeason, models: ModelSet | None = None) -> None:
        self.store = store
        self.game = game
        self.names = Names.load(store)
        completed = store.seasons()
        if not completed:
            raise GameError("the database holds no completed season")
        self.latest = completed[-1]
        first = game.past[0].season if game.past else game.season
        self.models = models or load_models(first, self.latest)
        self.real: dict[int, Event] = (
            {e.round: e for e in store.events(game.season, game.season) if e.done} if game.mode == "replay" else {}
        )
        self._events = [e for e in store.events(last=min(first - 1, self.latest)) if e.done]
        self._info = store.drivers()
        self.history = self._rebuild()
        self._weekend: Weekend | None = None

    # -- set-up ---------------------------------------------------------------------------
    @classmethod
    def replay(
        cls,
        store: Store,
        season: int,
        from_round: int = 1,
        team: str | None = None,
        name: str = "",
        seed: int | None = None,
    ) -> League:
        """A past season. Rounds before ``from_round`` keep their real results."""
        events = [e for e in store.events(season, season) if e.done]
        if not events or season not in store.seasons():
            raise GameError(f"no complete data for {season}")
        if not 1 <= from_round <= len(events):
            raise GameError(f"{season} had rounds 1 to {len(events)}")
        if season <= store.seasons(completed_only=False)[0]:
            raise GameError("the first season in the database has no past to learn from")
        game = SavedSeason(
            name=name or f"{season} replay",
            mode="replay",
            season=season,
            seed=seed if seed is not None else random.randrange(10**9),
            team=team,
            seats=[Seat(driver=e.driver, team=e.team) for e in events[from_round - 1].entrants],
            calendar=[CalendarItem(name=e.name, circuit=e.circuit, date=e.date, sprint=e.sprint) for e in events],
            played=[
                Played(
                    how="real",
                    item=CalendarItem(name=e.name, circuit=e.circuit, date=e.date, sprint=e.sprint),
                    lines=to_lines(e),
                )
                for e in events[: from_round - 1]
            ],
        )
        return cls(store, game)

    @classmethod
    def projection(cls, store: Store, team: str | None = None, name: str = "", seed: int | None = None) -> League:
        """The season after the newest completed one, continued from its real results if it has begun."""
        last = store.seasons()[-1]
        season = last + 1
        previous = [e for e in store.events(last, last) if e.done]
        published = store.events(season, season)
        under_way = [e for e in published if e.done]
        calendar = [CalendarItem(name=e.name, circuit=e.circuit, date=e.date, sprint=e.sprint) for e in published]
        if not calendar:
            calendar = [
                CalendarItem(name=e.name, circuit=e.circuit, date=next_year(e.date), sprint=e.sprint) for e in previous
            ]
        game = SavedSeason(
            name=name or f"{season} projection",
            mode="projection",
            season=season,
            seed=seed if seed is not None else random.randrange(10**9),
            team=team,
            seats=[Seat(driver=e.driver, team=e.team) for e in (under_way or previous)[-1].entrants],
            calendar=calendar,
            # a season that has already begun starts from its real results
            played=[Played(how="real", item=calendar[n], lines=to_lines(e)) for n, e in enumerate(under_way)],
        )
        return cls(store, game)

    def _rebuild(self) -> History:
        g = self.game
        first = g.past[0].season if g.past else g.season
        history = replay_history(self._events, self._info, first)
        for past in g.past:
            for n, p in enumerate(past.events, 1):
                history.update(to_event(past.season, n, len(past.events), p))
        for event in self.done_events():
            history.update(event)
        history.begin_season(g.season)
        return history

    def done_events(self) -> list[Event]:
        g = self.game
        return [to_event(g.season, n, len(g.calendar), p) for n, p in enumerate(g.played, 1)]

    def _seats_for(self, round_: int) -> list[Entrant]:
        """Line-up of a round: the real one in an unedited replay, otherwise the player's."""
        g = self.game
        if self.follows_reality and round_ in self.real:
            return [
                Entrant(e.driver, e.team, e.lineage) for e in self.real[round_].entrants if e.outcome != "did not start"
            ]
        return [Entrant(s.driver, s.team, lineage(s.team)) for s in g.seats]

    @property
    def follows_reality(self) -> bool:
        return self.game.mode == "replay" and self.game.real_grids

    def _blank(self, round_: int) -> Event:
        g = self.game
        i = g.calendar[round_ - 1]
        event = Event(g.season, round_, i.name, i.circuit, i.date, i.sprint)
        # only tomorrow's line-up is known; later rounds assume it stays the same
        return blank(event, self._seats_for(min(round_, g.round)))

    def _adjustments(self) -> Adjustments:
        return Adjustments(dict(self.game.strength), dict(self.game.reliability))

    def _adjust(self, rows: RaceRows, p: Prediction) -> Prediction:
        g = self.game
        bump = np.array([g.strength.get(e.driver, 0.0) + g.strength.get(e.lineage, 0.0) for e in rows.entrants])
        risk = np.array([g.reliability.get(e.driver, 1.0) * g.reliability.get(e.lineage, 1.0) for e in rows.entrants])
        return Prediction(p.strength + bump, np.clip(p.dnf * risk, 0.0, 0.95), p.quali + bump)

    # -- the next race ------------------------------------------------------------------------
    def _rng(self, what: str) -> np.random.Generator:
        g = self.game
        return np.random.default_rng(random.Random(f"{g.seed}:{g.season}:{g.round}:{what}").getrandbits(63))

    def weekend(self) -> Weekend:
        """Qualify the next race (and run its sprint). The same save always gives the same weekend."""
        g = self.game
        if g.over:
            raise GameError("the season is over")
        if self._weekend is not None:
            return self._weekend
        event = self._blank(g.round)
        last = len(g.calendar)
        rows = self.history.rows(event, False, last)
        before = self._adjust(rows, self.models.pre_weekend.predict(rows))
        event.entrants = rows.entrants
        real = self.real.get(g.round) if self.follows_reality and not g.edited else None
        if real is not None:
            known = {e.driver: e for e in real.entrants}
            for e in event.entrants:
                e.grid, e.quali, e.quali_gap = known[e.driver].grid, known[e.driver].quali, known[e.driver].quali_gap
        else:
            rng = self._rng("quali")
            place, _ = sample_positions(before.quali, np.zeros(len(event.entrants)), 1, rng)
            for e, p in zip(event.entrants, place[0], strict=True):
                e.quali = e.grid = int(p)
                e.quali_gap = QUALI_GAPS[min(int(p), len(QUALI_GAPS)) - 1] * float(rng.uniform(0.8, 1.2))
        if event.sprint:
            place, out = sample_positions(before.strength, before.dnf * SPRINT_DNF, 1, self._rng("sprint"))
            rules = rules_for(g.season, g.round, last)
            for e, p, dead in zip(event.entrants, place[0], out[0], strict=True):
                e.sprint_position = None if dead else int(p)
                e.sprint_points = rules.sprint_points(e.sprint_position)
        rows = self.history.rows(event, True, last)
        prediction = self._adjust(rows, self.models.race_day.predict(rows))
        o = odds(prediction.strength, prediction.dnf, 8000, event.id)
        self._weekend = Weekend(event, rows, prediction, o, real is not None)
        return self._weekend

    def quick(self) -> Played:
        """Draw the result straight from the model."""
        w = self.weekend()
        rng = self._rng("race")
        place, out = sample_positions(w.prediction.strength, w.prediction.dnf, 1, rng)
        lap = np.where(out[0], -np.inf, 0.6 * w.prediction.strength + rng.gumbel(size=len(place[0])))
        quickest = int(np.argmax(lap))
        for i, e in enumerate(w.rows.entrants):
            e.position = int(place[0, i])
            e.classified = None if out[0, i] else e.position
            e.outcome = "retired" if out[0, i] else "finished"
            e.fastest_lap = i == quickest
        return self._record(w.event, "quick")

    def reality(self) -> Played:
        """Use what really happened (replays only)."""
        real = self.real.get(self.game.round)
        if real is None:
            raise GameError("there is no real result for this race")
        self.weekend()
        return self._record(real, "real")

    def config(self, play: bool, distance: float = 1.0, difficulty: float = 0.75) -> RaceConfig:
        """The next race for the Pit Wall engine; ``play`` puts the player on their team's pit wall."""
        g = self.game
        w = self.weekend()
        if play and (g.team is None or all(e.team != g.team for e in w.event.entrants)):
            raise GameError("pick a team that is on the grid first")
        spec = track_spec(w.event.circuit, circuit_facts(self.store, w.event.circuit))
        seed = random.Random(f"{g.seed}:{g.season}:{g.round}:engine").getrandbits(31)
        return race_config(w.rows, w.prediction, spec, self.names, seed, g.team if play else None, distance, difficulty)

    def record_race(self, race: Race, played: bool) -> Played:
        """Take the result of a watched or played race."""
        w = self.weekend()
        ai = None
        if played and self.game.team:
            shadow = Race(race.config.model_copy(update={"controlled": []})).run()
            ai = sum(r.points for r in shadow.classification() if r.team_id == self.game.team)
        return self._record(finished_event(w.event, race), "played" if played else "watched", ai)

    def _record(
        self, event: Event, how: Literal["real", "quick", "watched", "played"], ai: float | None = None
    ) -> Played:
        g = self.game
        w = self.weekend()
        chances = w.chances()
        mine = expected = None
        rules = rules_for(g.season, g.round, len(g.calendar))
        if g.team:
            mine = sum(rules.race_points(e.classified, e.fastest_lap) for e in event.entrants if e.team == g.team)
            expected = w.expected_points(g.team)
        entry = Played(
            how=how,
            item=g.calendar[g.round - 1],
            lines=to_lines(event),
            win={d: round(c[0], 4) for d, c in chances.items()},
            podium={d: round(c[1], 4) for d, c in chances.items()},
            expected={d: round(c[4], 2) for d, c in chances.items()},
            my_points=mine,
            my_expected=expected,
            ai_points=ai,
        )
        g.played.append(entry)
        self.history.update(to_event(g.season, len(g.played), len(g.calendar), entry))
        self._weekend = None
        return entry

    # -- the championship ------------------------------------------------------------------------
    def standings(self, kind: str = "drivers") -> list[Standing]:
        points: dict[str, float] = {}
        places: dict[str, list[int]] = {}
        g = self.game
        for s in g.seats:
            key = s.driver if kind == "drivers" else s.team
            points.setdefault(key, 0.0)
            places.setdefault(key, [0] * 40)
        for event in self.done_events():
            for e in event.entrants:
                key = e.driver if kind == "drivers" else e.team
                points[key] = points.get(key, 0.0) + e.points + e.sprint_points
                places.setdefault(key, [0] * 40)
                if e.classified:
                    places[key][min(e.classified, 39)] += 1
        order = sorted(points, key=lambda k: (-points[k], [-n for n in places[k]], k))
        return [Standing(k, points[k], places[k][1], sum(places[k][1:4])) for k in order]

    def project(self, sims: int = 10_000, with_grid: bool = False) -> SeasonOdds:
        """Title odds from here. ``with_grid`` uses the starting grid of the next race."""
        g = self.game
        remaining = [self._blank(n) for n in range(g.round, len(g.calendar) + 1)]
        next_model = None
        if with_grid and remaining and self._weekend is not None:
            remaining[0] = self._weekend.event
            next_model = self.models.race_day
        return simulate(
            self.models.pre_weekend, self.history, remaining, self.done_events(), sims,
            random.Random(f"{g.seed}:{g.season}:{g.round}:odds").getrandbits(31), self.models.dynamics,
            self._adjustments(), len(g.calendar), next_model,
        )  # fmt: skip

    def project_job(self, sims: int, with_grid: bool = False) -> Callable[[], SeasonOdds]:
        """``project`` frozen in time: safe to run in a thread while the game goes on."""
        twin = copy.copy(self)
        twin.game = self.game.model_copy(deep=True)
        twin.history = copy.deepcopy(self.history)
        twin._weekend = copy.deepcopy(self._weekend)
        return lambda: twin.project(sims, with_grid)

    def store_odds(self, result: SeasonOdds) -> OddsPoint:
        point = OddsPoint(
            after=len(self.game.played),
            drivers={k: round(v, 4) for k, v in result.title().items()},
            teams={k: round(v, 4) for k, v in result.team_title().items()},
        )
        self.game.odds = [o for o in self.game.odds if o.after != point.after] + [point]
        return point

    # -- editing the world --------------------------------------------------------------------------
    def swap(self, a: str, b: str) -> None:
        """Exchange the seats of two drivers from now on."""
        seats = {s.driver: s for s in self.game.seats}
        if a not in seats or b not in seats or a == b:
            raise GameError("pick two different drivers who have a seat")
        seats[a].team, seats[b].team = seats[b].team, seats[a].team
        self._edited()

    def hire(self, seat: str, newcomer: str) -> None:
        """Replace the driver in a seat with anybody from the database."""
        if newcomer not in self.names.drivers:
            raise GameError(f"unknown driver {newcomer!r}")
        if any(s.driver == newcomer for s in self.game.seats):
            raise GameError(f"{self.names.driver(newcomer)} already has a seat: use a swap")
        for s in self.game.seats:
            if s.driver == seat:
                s.driver = newcomer
                self._edited()
                return
        raise GameError(f"{seat} has no seat")

    def tune(self, key: str, strength: float | None = None, reliability: float | None = None) -> None:
        """What-if: add strength to, or scale the retirement risk of, a driver or team lineage."""
        g = self.game
        if strength is not None:
            g.strength[key] = max(-4.0, min(4.0, round(strength, 2)))
            if g.strength[key] == 0:
                del g.strength[key]
        if reliability is not None:
            g.reliability[key] = max(0.0, min(5.0, round(reliability, 2)))
            if g.reliability[key] == 1:
                del g.reliability[key]
        self._weekend = None

    def _edited(self) -> None:
        self.game.real_grids = False
        self._weekend = None

    def apply_lineup(self, path: Path) -> None:
        """Load seats (and optionally the calendar) from a JSON file written by ``write_lineup``."""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            seats = [Seat.model_validate(s) for s in data["seats"]]
            calendar = [CalendarItem.model_validate(c) for c in data.get("calendar", [])]
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValidationError) as exc:
            raise GameError(f"{path.name} is not a valid line-up file: {type(exc).__name__}") from exc
        if len(seats) < 4 or len({s.driver for s in seats}) != len(seats):
            raise GameError("a line-up needs at least four seats and no driver twice")
        for s in seats:
            if s.driver not in self.names.drivers:
                raise GameError(f"unknown driver {s.driver!r}")
        self.game.seats = seats
        if calendar:
            if self.game.played:
                raise GameError("the calendar can only change before round 1")
            self.game.calendar = calendar
        self._edited()

    def write_lineup(self, path: Path) -> None:
        g = self.game
        data = {"seats": [s.model_dump() for s in g.seats], "calendar": [c.model_dump() for c in g.calendar]}
        write_atomic(path, json.dumps(data, indent=1))

    # -- history -------------------------------------------------------------------------------------
    def next_season(self) -> None:
        """Archive a finished season and roll the same save into the next year."""
        g = self.game
        if not g.over:
            raise GameError("there are races left to run")
        g.past.append(
            PastSeason(
                season=g.season,
                champion=self.standings()[0].id,
                team_champion=self.standings("teams")[0].id,
                events=g.played,
            )
        )
        g.calendar = [c.model_copy(update={"date": next_year(c.date)}) for c in g.calendar]
        g.season += 1
        g.mode = "projection"
        g.real_grids = False
        g.played, g.odds = [], []
        self.real = {}
        self.history.begin_season(g.season)
        self._weekend = None

    def real_table(self, kind: str = "drivers") -> list[tuple[str, float, int]]:
        """The official final table of a replayed season."""
        return self.store.standings(self.game.season, "drivers" if kind == "drivers" else "constructors")

    def records(self) -> list[tuple[str, int, int, int, float]]:
        """(driver, titles, wins, podiums, points) over every race in this save."""
        table: dict[str, list[float]] = {}
        g = self.game
        years = [(p.season, p.events, p.champion) for p in g.past] + [(g.season, g.played, "")]
        for season, events, champion in years:
            for n, p in enumerate(events, 1):
                for e in to_event(season, n, len(events), p).entrants:
                    row = table.setdefault(e.driver, [0, 0, 0, 0])
                    row[1] += e.classified == 1
                    row[2] += e.classified is not None and e.classified <= 3
                    row[3] += e.points + e.sprint_points
            if champion:
                table[champion][0] += 1
        ranked = sorted(table.items(), key=lambda kv: (-kv[1][0], -kv[1][1], -kv[1][3], kv[0]))
        return [(d, int(r[0]), int(r[1]), int(r[2]), r[3]) for d, r in ranked]

    def head_to_head(self, a: str, b: str) -> tuple[int, int, int, int]:
        """Races where a beat b, b beat a, then the same for qualifying."""
        out = [0, 0, 0, 0]
        g = self.game
        for events in [*[p.events for p in g.past], g.played]:
            for p in events:
                rows = {x.driver: x for x in p.lines}
                if a in rows and b in rows:
                    x, y = rows[a], rows[b]
                    out[0 if x.position < y.position else 1] += 1
                    if x.quali and y.quali:
                        out[2 if x.quali < y.quali else 3] += 1
        return out[0], out[1], out[2], out[3]


def next_year(day: str) -> str:
    """The same weekday, 52 weeks later."""
    return (date.fromisoformat(day) + timedelta(days=364)).isoformat()


def surprises(p: Played, count: int = 3) -> list[tuple[str, float, int]]:
    """(driver, expected place, actual place), biggest difference first."""
    rows = [(x.driver, p.expected[x.driver], x.position) for x in p.lines if x.driver in p.expected]
    return sorted(rows, key=lambda r: -abs(r[1] - r[2]))[:count]
