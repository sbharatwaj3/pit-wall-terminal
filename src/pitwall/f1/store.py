"""The local database: schema, loading from Jolpica responses, validation and typed reads."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

from ..sim.loader import user_dir
from .client import JolpicaClient
from .lineage import LINEAGE, lineage
from .points import CONSTRUCTOR_ADJUSTMENTS, rules_for

FIRST_SEASON = 2010
SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS seasons (season INTEGER PRIMARY KEY, rounds INTEGER NOT NULL, completed INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS circuits (
    circuit_id TEXT PRIMARY KEY, name TEXT NOT NULL, locality TEXT, country TEXT, lat REAL, lon REAL);
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY,           -- season * 100 + round
    season INTEGER NOT NULL REFERENCES seasons, round INTEGER NOT NULL, name TEXT NOT NULL,
    circuit_id TEXT NOT NULL REFERENCES circuits, date TEXT NOT NULL, sprint INTEGER NOT NULL,
    UNIQUE (season, round));
CREATE TABLE IF NOT EXISTS drivers (
    driver_id TEXT PRIMARY KEY, code TEXT, number INTEGER, name TEXT NOT NULL, born TEXT, nationality TEXT);
CREATE TABLE IF NOT EXISTS teams (team_id TEXT PRIMARY KEY, name TEXT NOT NULL, lineage TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS team_lineage (
    team_id TEXT PRIMARY KEY, lineage TEXT NOT NULL, first_season INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS entries (
    event_id INTEGER NOT NULL REFERENCES events, driver_id TEXT NOT NULL REFERENCES drivers,
    team_id TEXT NOT NULL REFERENCES teams, number INTEGER, PRIMARY KEY (event_id, driver_id));
CREATE TABLE IF NOT EXISTS results (
    event_id INTEGER NOT NULL REFERENCES events, session TEXT NOT NULL CHECK (session IN ('race', 'sprint')),
    driver_id TEXT NOT NULL REFERENCES drivers, team_id TEXT NOT NULL REFERENCES teams,
    grid INTEGER,                           -- 0 = pit lane start
    position INTEGER NOT NULL,              -- order in the official document, everybody included
    classified INTEGER,                     -- finishing position, NULL when not classified
    outcome TEXT NOT NULL,                  -- finished / retired / disqualified / did not start
    status TEXT NOT NULL, points REAL NOT NULL, laps INTEGER NOT NULL, millis INTEGER,
    fastest_rank INTEGER, fastest_lap_ms INTEGER, PRIMARY KEY (event_id, session, driver_id));
CREATE TABLE IF NOT EXISTS quali (
    event_id INTEGER NOT NULL REFERENCES events, driver_id TEXT NOT NULL REFERENCES drivers,
    team_id TEXT NOT NULL REFERENCES teams, position INTEGER NOT NULL, q1_ms INTEGER, q2_ms INTEGER, q3_ms INTEGER,
    PRIMARY KEY (event_id, driver_id));
CREATE TABLE IF NOT EXISTS pit_stops (
    event_id INTEGER NOT NULL REFERENCES events, driver_id TEXT NOT NULL, stop INTEGER NOT NULL, lap INTEGER NOT NULL,
    duration_ms INTEGER, PRIMARY KEY (event_id, driver_id, stop));
CREATE TABLE IF NOT EXISTS laps (
    event_id INTEGER NOT NULL REFERENCES events, driver_id TEXT NOT NULL, lap INTEGER NOT NULL,
    position INTEGER, time_ms INTEGER, PRIMARY KEY (event_id, driver_id, lap)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS stints (
    event_id INTEGER NOT NULL REFERENCES events, driver_id TEXT NOT NULL, stint INTEGER NOT NULL,
    compound TEXT, first_lap INTEGER NOT NULL, laps INTEGER NOT NULL, degradation REAL,
    PRIMARY KEY (event_id, driver_id, stint));
CREATE TABLE IF NOT EXISTS weather (
    event_id INTEGER PRIMARY KEY REFERENCES events, wet INTEGER, rain_share REAL, air_temp REAL, track_temp REAL,
    safety_car INTEGER, source TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS standings (
    season INTEGER NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('drivers', 'constructors')), id TEXT NOT NULL,
    position INTEGER, points REAL NOT NULL, wins INTEGER NOT NULL, PRIMARY KEY (season, kind, id));
CREATE TABLE IF NOT EXISTS outlines (circuit_id TEXT PRIMARY KEY REFERENCES circuits, points TEXT NOT NULL);
"""


def default_db() -> Path:
    return user_dir() / "f1" / "f1.sqlite3"


def cache_dir() -> Path:
    return user_dir() / "f1" / "cache"


def parse_time(text: str | None) -> int | None:
    """``1:23.456`` or ``23.456`` in milliseconds; blank or odd values give None."""
    if not text:
        return None
    try:
        seconds = 0.0
        for part in text.split(":"):
            seconds = seconds * 60 + float(part)
    except ValueError:
        return None
    return round(seconds * 1000)


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def outcome_of(position_text: str, status: str) -> str:
    """Collapse the many historic status strings into four outcomes."""
    # some disqualified cars carry a numeric position text, so the status is checked first
    if position_text in ("D", "E") or status.lower() in ("disqualified", "excluded"):
        return "disqualified"
    if position_text.isdigit():
        return "finished"
    if position_text in ("W", "F") or status.lower() in ("did not start", "withdrew", "did not qualify", "107% rule"):
        return "did not start"
    return "retired"


@dataclass(slots=True)
class Entrant:
    """One driver at one event, as far as it is known. Result fields are None before the race."""

    driver: str
    team: str
    lineage: str
    grid: int | None = None
    quali: int | None = None
    quali_gap: float | None = None  # fraction slower than the best comparable lap
    position: int | None = None
    classified: int | None = None
    outcome: str = ""
    points: float = 0.0
    sprint_position: int | None = None
    sprint_points: float = 0.0
    fastest_lap: bool = False
    pit_ms: float | None = None

    @property
    def retired(self) -> bool:
        return self.outcome == "retired"

    @property
    def started(self) -> bool:
        return self.outcome not in ("", "did not start")


@dataclass(slots=True)
class Event:
    season: int
    round: int
    name: str
    circuit: str
    date: str
    sprint: bool
    entrants: list[Entrant] = field(default_factory=list)
    wet: bool | None = None
    safety_car: bool | None = None
    laps: int | None = None
    stops: float | None = None  # average pit stops per car
    degradation: float | None = None  # typical seconds lost per lap of tyre age

    @property
    def id(self) -> int:
        return self.season * 100 + self.round

    @property
    def done(self) -> bool:
        return any(e.outcome for e in self.entrants)


@dataclass(slots=True, frozen=True)
class DriverInfo:
    id: str
    name: str
    code: str
    number: int
    born: str


class Store:
    """The SQLite file. Use as a context manager."""

    def __init__(self, path: Path | str | None = None) -> None:
        path = default_db() if path is None else path
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        try:
            self.conn = sqlite3.connect(path)
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise OSError("the F1 database was made by a newer version of Pit Wall")
            self.conn.executescript(SCHEMA)
            self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        except sqlite3.DatabaseError as exc:
            raise OSError(f"F1 database is unusable: {exc}") from exc
        self.conn.execute("PRAGMA foreign_keys = ON")
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO team_lineage VALUES (?,?,?)", [(k, *v) for k, v in LINEAGE.items()]
            )

    def __enter__(self) -> Store:
        return self

    def __exit__(self, kind: type[BaseException] | None, value: BaseException | None, tb: TracebackType | None) -> None:
        self.conn.close()

    # -- writing ------------------------------------------------------------------------
    def _driver(self, d: dict[str, Any]) -> str:
        driver_id = str(d["driverId"])
        name = f"{d.get('givenName', '')} {d.get('familyName', '')}".strip() or driver_id
        code = str(d.get("code") or d.get("familyName", driver_id)[:3]).upper()
        self.conn.execute(
            "INSERT INTO drivers VALUES (?,?,?,?,?,?) ON CONFLICT(driver_id) DO UPDATE SET code=excluded.code,"
            "number=COALESCE(excluded.number, number), name=excluded.name, born=excluded.born",
            (driver_id, code, _int(d.get("permanentNumber")), name, d.get("dateOfBirth"), d.get("nationality")),
        )
        return driver_id

    def _team(self, c: dict[str, Any]) -> str:
        team_id = str(c["constructorId"])
        self.conn.execute(
            "INSERT INTO teams VALUES (?,?,?) ON CONFLICT(team_id) DO UPDATE SET name=excluded.name",
            (team_id, c.get("name", team_id), lineage(team_id)),
        )
        return team_id

    def add_schedule(self, season: int, races: Iterable[dict[str, Any]]) -> None:
        rows = list(races)
        with self.conn:
            self.conn.execute(
                "INSERT INTO seasons VALUES (?,?,0) ON CONFLICT(season) DO UPDATE SET rounds=excluded.rounds",
                (season, len(rows)),
            )
            for r in rows:
                c = r["Circuit"]
                place = c.get("Location", {})
                lat, lon = place.get("lat"), place.get("long")
                self.conn.execute(
                    "INSERT OR IGNORE INTO circuits VALUES (?,?,?,?,?,?)",
                    (c["circuitId"], c["circuitName"], place.get("locality"), place.get("country"), lat, lon),
                )
                self.conn.execute(
                    "INSERT INTO events VALUES (?,?,?,?,?,?,?) ON CONFLICT(event_id) DO UPDATE SET name=excluded.name,"
                    "circuit_id=excluded.circuit_id, date=excluded.date, sprint=excluded.sprint",
                    (
                        season * 100 + int(r["round"]), season, int(r["round"]), r["raceName"], c["circuitId"],
                        r["date"], int("Sprint" in r),
                    ),
                )  # fmt: skip

    def add_results(self, races: Iterable[dict[str, Any]], session: str = "race") -> None:
        key = "Results" if session == "race" else "SprintResults"
        with self.conn:
            for race in races:
                event_id = int(race["season"]) * 100 + int(race["round"])
                for r in race.get(key, []):
                    driver, team = self._driver(r["Driver"]), self._team(r["Constructor"])
                    if session == "race":
                        self.conn.execute(
                            "INSERT OR REPLACE INTO entries VALUES (?,?,?,?)",
                            (event_id, driver, team, _int(r.get("number"))),
                        )
                    text, status = str(r["positionText"]), str(r.get("status", ""))
                    outcome = outcome_of(text, status)
                    fastest = r.get("FastestLap") or {}
                    self.conn.execute(
                        "INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            event_id, session, driver, team, _int(r.get("grid")), int(r["position"]),
                            int(text) if outcome == "finished" else None, outcome, status, float(r["points"]),
                            int(r.get("laps") or 0), _int((r.get("Time") or {}).get("millis")),
                            _int(fastest.get("rank")), parse_time((fastest.get("Time") or {}).get("time")),
                        ),
                    )  # fmt: skip

    def add_quali(self, races: Iterable[dict[str, Any]]) -> None:
        with self.conn:
            for race in races:
                event_id = int(race["season"]) * 100 + int(race["round"])
                for r in race.get("QualifyingResults", []):
                    times = [parse_time(r.get(q)) for q in ("Q1", "Q2", "Q3")]
                    row = (
                        event_id,
                        self._driver(r["Driver"]),
                        self._team(r["Constructor"]),
                        int(r["position"]),
                        *times,
                    )
                    self.conn.execute("INSERT OR REPLACE INTO quali VALUES (?,?,?,?,?,?,?)", row)

    def add_pit_stops(self, races: Iterable[dict[str, Any]]) -> None:
        with self.conn:
            for race in races:
                event_id = int(race["season"]) * 100 + int(race["round"])
                self.conn.executemany(
                    "INSERT OR REPLACE INTO pit_stops VALUES (?,?,?,?,?)",
                    [
                        (event_id, p["driverId"], int(p["stop"]), int(p["lap"]), parse_time(p.get("duration")))
                        for p in race.get("PitStops", [])
                    ],
                )

    def add_laps(self, races: Iterable[dict[str, Any]]) -> None:
        with self.conn:
            for race in races:
                event_id = int(race["season"]) * 100 + int(race["round"])
                self.conn.executemany(
                    "INSERT OR REPLACE INTO laps VALUES (?,?,?,?,?)",
                    [
                        (
                            event_id,
                            t["driverId"],
                            int(lap["number"]),
                            _int(t.get("position")),
                            parse_time(t.get("time")),
                        )
                        for lap in race.get("Laps", [])
                        for t in lap["Timings"]
                    ],
                )

    def add_standings(self, season: int, kind: str, rows: Iterable[dict[str, Any]]) -> None:
        with self.conn:
            for r in rows:
                key = r["Driver"]["driverId"] if kind == "drivers" else r["Constructor"]["constructorId"]
                self.conn.execute(
                    "INSERT OR REPLACE INTO standings VALUES (?,?,?,?,?,?)",
                    (season, kind, key, _int(r.get("position")), float(r["points"]), int(r["wins"])),
                )

    def finish_season(self, season: int) -> bool:
        """Mark a season completed once every scheduled round has a result."""
        done = self.conn.execute(
            "SELECT COUNT(DISTINCT event_id) FROM results JOIN events USING (event_id) "
            "WHERE season=? AND session='race'",
            (season,),
        ).fetchone()[0]
        rounds = self.conn.execute("SELECT rounds FROM seasons WHERE season=?", (season,)).fetchone()[0]
        with self.conn:
            self.conn.execute("UPDATE seasons SET completed=? WHERE season=?", (int(done == rounds), season))
        return bool(done == rounds)

    # -- reading ------------------------------------------------------------------------
    def seasons(self, completed_only: bool = True) -> list[int]:
        where = "WHERE completed" if completed_only else ""
        return [r[0] for r in self.conn.execute(f"SELECT season FROM seasons {where} ORDER BY season")]

    def drivers(self) -> dict[str, DriverInfo]:
        return {
            r[0]: DriverInfo(r[0], r[1], r[2] or r[0][:3].upper(), r[3] or 0, r[4] or "1990-01-01")
            for r in self.conn.execute("SELECT driver_id, name, code, number, born FROM drivers")
        }

    def teams(self) -> dict[str, tuple[str, str]]:
        """id -> (display name, lineage)"""
        return {r[0]: (r[1], r[2]) for r in self.conn.execute("SELECT team_id, name, lineage FROM teams")}

    def circuits(self) -> dict[str, tuple[str, str, str]]:
        """id -> (name, locality, country)"""
        return {
            r[0]: (r[1], r[2] or "", r[3] or "")
            for r in self.conn.execute("SELECT circuit_id, name, locality, country FROM circuits")
        }

    def standings(self, season: int, kind: str) -> list[tuple[str, float, int]]:
        """(id, points, wins) in official order."""
        rows = self.conn.execute(
            "SELECT id, points, wins FROM standings WHERE season=? AND kind=? "
            "ORDER BY position IS NULL, position, points DESC",
            (season, kind),
        )
        return [(r[0], r[1], r[2]) for r in rows]

    def events(self, first: int = FIRST_SEASON, last: int = 9999) -> list[Event]:
        """Every event in date order with whatever is known about its entrants."""
        out: dict[int, Event] = {}
        for r in self.conn.execute(
            "SELECT event_id, season, round, name, circuit_id, date, sprint FROM events "
            "WHERE season BETWEEN ? AND ? ORDER BY season, round",
            (first, last),
        ):
            out[r[0]] = Event(r[1], r[2], r[3], r[4], r[5], bool(r[6]))
        rows: dict[tuple[int, str], Entrant] = {}
        teams = self.teams()
        for r in self.conn.execute(
            "SELECT event_id, driver_id, team_id, grid, position, classified, outcome, points, fastest_rank, laps "
            "FROM results WHERE session='race' ORDER BY event_id, position"
        ):
            if r[0] not in out:
                continue
            e = Entrant(r[1], r[2], teams[r[2]][1], r[3], None, None, r[4], r[5], r[6], r[7])
            e.fastest_lap = r[8] == 1
            rows[r[0], r[1]] = e
            out[r[0]].entrants.append(e)
            out[r[0]].laps = max(out[r[0]].laps or 0, r[9])
        best: dict[int, list[int | None]] = {
            r[0]: [r[1], r[2], r[3]]
            for r in self.conn.execute(
                "SELECT event_id, MIN(q1_ms), MIN(q2_ms), MIN(q3_ms) FROM quali GROUP BY event_id"
            )
        }
        for event_id, driver, team, position, *times in self.conn.execute(
            "SELECT event_id, driver_id, team_id, position, q1_ms, q2_ms, q3_ms FROM quali"
        ):
            if event_id not in out:
                continue
            entrant = rows.get((event_id, driver))
            if entrant is None:
                if out[event_id].done:
                    continue  # qualified but never took part in the race
                entrant = Entrant(driver, team, teams[team][1])
                rows[event_id, driver] = entrant
                out[event_id].entrants.append(entrant)
            entrant.quali = position
            # compare within the same part of qualifying: the track gets faster every round
            gaps = [t / b - 1.0 for t, b in zip(times, best[event_id], strict=True) if t and b]
            if gaps:
                entrant.quali_gap = min(gaps)
        for event_id, driver, position, points in self.conn.execute(
            "SELECT event_id, driver_id, classified, points FROM results WHERE session='sprint'"
        ):
            if (event_id, driver) in rows:
                rows[event_id, driver].sprint_position = position
                rows[event_id, driver].sprint_points = points
        pits: dict[int, dict[str, list[int]]] = {}
        for event_id, driver, ms in self.conn.execute("SELECT event_id, driver_id, duration_ms FROM pit_stops"):
            pits.setdefault(event_id, {}).setdefault(driver, []).append(ms or 0)
        for event_id, by_driver in pits.items():
            if event_id not in out:
                continue
            finishers = [e for e in out[event_id].entrants if e.classified is not None]
            out[event_id].stops = sum(len(by_driver.get(e.driver, [])) for e in finishers) / max(len(finishers), 1)
            clean = sorted(ms for stops in by_driver.values() for ms in stops if 10_000 < ms < 60_000)
            for e in out[event_id].entrants:
                mine = sorted(ms for ms in by_driver.get(e.driver, []) if 10_000 < ms < 60_000)
                if mine and len(clean) >= 5:
                    e.pit_ms = float(mine[0] - clean[len(clean) // 2])  # best stop against the median
        for event_id, slope in self.conn.execute(
            "SELECT event_id, AVG(MAX(-0.1, MIN(0.4, degradation))) FROM stints "
            "WHERE degradation IS NOT NULL GROUP BY event_id"
        ):
            if event_id in out:
                out[event_id].degradation = slope
        for event_id, wet, safety in self.conn.execute("SELECT event_id, wet, safety_car FROM weather"):
            if event_id in out:
                out[event_id].wet = None if wet is None else bool(wet)
                out[event_id].safety_car = None if safety is None else bool(safety)
        return list(out.values())


# -- filling the store ------------------------------------------------------------------------------


def _races(client: JolpicaClient, resource: str, refresh: bool = False) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in client.pages(resource, refresh):
        out += page["RaceTable"]["Races"]
    return out


def fetch_season(
    store: Store,
    client: JolpicaClient,
    season: int,
    pits: bool = True,
    laps: bool = False,
    refresh: bool = False,
    log: Callable[[str], None] = lambda _: None,
) -> bool:
    """Download one season (or replay it from the cache). Returns True if it is complete."""
    schedule = _races(client, f"{season}/races", refresh)
    if not schedule:
        return False
    store.add_schedule(season, schedule)
    results = _races(client, f"{season}/results", refresh)
    store.add_results(results)
    store.add_quali(_races(client, f"{season}/qualifying", refresh))
    if season >= 2021:
        store.add_results(_races(client, f"{season}/sprint", refresh), "sprint")
    if results:
        for kind, path, key in (
            ("drivers", "driverstandings", "DriverStandings"),
            ("constructors", "constructorstandings", "ConstructorStandings"),
        ):
            rows: list[dict[str, Any]] = []
            for page in client.pages(f"{season}/{path}", refresh):
                for table in page["StandingsTable"]["StandingsLists"]:
                    rows += table.get(key, [])
            store.add_standings(season, kind, rows)
    rounds = sorted({int(r["round"]) for r in results})
    if pits and season >= 2011:
        for n in rounds:
            store.add_pit_stops(_races(client, f"{season}/{n}/pitstops"))
    if laps:
        for n in rounds:
            store.add_laps(_races(client, f"{season}/{n}/laps"))
    complete = store.finish_season(season)
    log(f"{season}: {len(rounds)}/{len(schedule)} races{'' if complete else ' (season not finished)'}")
    return complete


# -- validation --------------------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class SeasonCheck:
    season: int
    events: int
    results: int
    quali: int
    sprints: int
    pit_stops: int
    laps: int
    stints: int
    weather: int
    problems: tuple[str, ...]
    notes: tuple[str, ...]


def validate(store: Store) -> list[SeasonCheck]:
    """Row counts, duplicate checks, and points recomputed from positions against the official tables."""
    out = []
    counts = "SELECT COUNT(*) FROM {} JOIN events USING (event_id) WHERE season=?"
    for season in store.seasons(completed_only=False):
        problems: list[str] = []
        notes: list[str] = []

        def count(table: str, extra: str = "", season: int = season) -> int:
            return int(store.conn.execute(counts.format(table) + extra, (season,)).fetchone()[0])

        events = store.events(season, season)
        run = [e for e in events if e.done]
        if not run:
            continue
        last = len(events)
        drivers: dict[str, float] = {}
        teams: dict[str, float] = {}
        for e in run:
            rules = rules_for(season, e.round, last)
            names = [x.driver for x in e.entrants]
            if len(set(names)) != len(names):
                problems.append(f"R{e.round}: duplicate entries")
            places = sorted(x.classified for x in e.entrants if x.classified is not None)
            if places != list(range(1, len(places) + 1)):
                problems.append(f"R{e.round}: finishing positions are not 1..{len(places)}")
            per_team = max((sum(x.team == t for x in e.entrants) for t in {x.team for x in e.entrants}), default=0)
            if per_team > 2:
                problems.append(f"R{e.round}: a team has {per_team} cars")
            missing = sum(x.quali is None for x in e.entrants)
            if missing > 3:
                notes.append(f"R{e.round}: {missing} entrants without a qualifying result")
            for x in e.entrants:
                expected = rules.race_points(x.classified, x.fastest_lap)
                if abs(expected - x.points) > 1e-6:
                    problems.append(f"R{e.round} {x.driver}: {x.points:g} points recorded, rules give {expected:g}")
                sprint = rules.sprint_points(x.sprint_position)
                if abs(sprint - x.sprint_points) > 1e-6:
                    problems.append(
                        f"R{e.round} {x.driver}: {x.sprint_points:g} sprint points recorded, rules give {sprint:g}"
                    )
                drivers[x.driver] = drivers.get(x.driver, 0.0) + expected + sprint
                teams[x.team] = teams.get(x.team, 0.0) + expected + sprint
        for kind, ours in (("drivers", drivers), ("constructors", teams)):
            official = {i: p for i, p, _ in store.standings(season, kind)}
            if not official:
                problems.append(f"no official {kind} standings")
            for key, points in official.items():
                adjust, why = (
                    CONSTRUCTOR_ADJUSTMENTS.get((season, key), (0.0, "")) if kind == "constructors" else (0, "")
                )
                if why:
                    notes.append(f"{key}: {adjust:+g} points, {why}")
                if abs(ours.get(key, 0.0) + adjust - points) > 1e-6:
                    problems.append(f"{kind} {key}: recomputed {ours.get(key, 0.0) + adjust:g}, official {points:g}")
        if len(run) < last:
            notes.append(f"{last - len(run)} scheduled rounds without results")
        out.append(
            SeasonCheck(
                season, len(run), count("results", " AND session='race'"), count("quali"),
                count("results", " AND session='sprint'"), count("pit_stops"), count("laps"), count("stints"),
                count("weather"), tuple(problems), tuple(notes),
            )
        )  # fmt: skip
    return out
