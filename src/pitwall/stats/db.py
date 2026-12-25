"""SQLite store of every finished race."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any

from ..sim.engine import Race
from ..sim.loader import user_dir

SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS races (
    id INTEGER PRIMARY KEY,
    played TEXT NOT NULL,
    mode TEXT NOT NULL,
    track_id TEXT NOT NULL,
    track TEXT NOT NULL,
    laps INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    wet INTEGER NOT NULL,
    passes INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    race_id INTEGER NOT NULL REFERENCES races(id) ON DELETE CASCADE,
    driver_id TEXT NOT NULL,
    driver TEXT NOT NULL,
    team_id TEXT NOT NULL,
    team TEXT NOT NULL,
    grid INTEGER NOT NULL,
    position INTEGER NOT NULL,
    classified INTEGER NOT NULL,
    laps INTEGER NOT NULL,
    time REAL,
    best_lap REAL,
    stops INTEGER NOT NULL,
    points REAL NOT NULL,
    human INTEGER NOT NULL,
    PRIMARY KEY (race_id, driver_id)
);
CREATE INDEX IF NOT EXISTS results_driver ON results(driver_id);
"""


@dataclass(slots=True, frozen=True)
class DriverRecord:
    driver: str
    races: int
    wins: int
    podiums: int
    poles: int
    points: float
    best: int
    average: float
    retirements: int


@dataclass(slots=True, frozen=True)
class TrackRecord:
    track: str
    races: int
    lap_time: float
    lap_driver: str
    most_wins: str
    wins: int


@dataclass(slots=True, frozen=True)
class HeadToHead:
    races: int
    ahead_a: int
    ahead_b: int
    quali_a: int
    quali_b: int
    points_a: float
    points_b: float


class StatsDB:
    """Thin wrapper around the database file. Use as a context manager."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            path = user_dir() / "stats.sqlite3"
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.conn = sqlite3.connect(path)
            self.conn.execute("PRAGMA foreign_keys = ON")
            version = self.conn.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise OSError("the statistics database was made by a newer version of Pit Wall")
            self.conn.executescript(SCHEMA)
            self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        except sqlite3.DatabaseError as exc:
            raise OSError(f"statistics database is unusable: {exc}") from exc

    def __enter__(self) -> StatsDB:
        return self

    def __exit__(self, kind: type[BaseException] | None, value: BaseException | None, tb: TracebackType | None) -> None:
        self.conn.close()

    def add_race(self, race: Race, mode: str, played: datetime) -> int:
        with self.conn:
            cursor = self.conn.execute(
                "INSERT INTO races (played, mode, track_id, track, laps, seed, wet, passes) VALUES (?,?,?,?,?,?,?,?)",
                (
                    played.isoformat(timespec="seconds"),
                    mode,
                    race.track.id,
                    race.track.name,
                    race.config.laps,
                    race.config.seed,
                    int(any(not c.is_dry for car in race.cars for c in car.used)),
                    race.passes,
                ),
            )
            race_id = int(cursor.lastrowid or 0)
            self.conn.executemany(
                "INSERT INTO results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        race_id, r.driver_id, r.driver, r.team_id, r.team, r.grid, r.position,
                        int(r.time is not None), r.laps, r.time, r.best_lap, r.stops, r.points,
                        int(r.car in race.controlled),
                    )
                    for r in race.classification()
                ],
            )  # fmt: skip
        return race_id

    def race_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM races").fetchone()[0])

    def driver_records(self, human_only: bool = False) -> list[DriverRecord]:
        where = "WHERE human = 1" if human_only else ""
        rows = self.conn.execute(
            f"""SELECT MAX(driver), COUNT(*), SUM(position = 1 AND classified), SUM(position <= 3 AND classified),
                SUM(grid = 1), SUM(points), MIN(position), AVG(position), SUM(1 - classified)
                FROM results {where} GROUP BY driver_id ORDER BY 3 DESC, 6 DESC, 1"""
        )
        return [DriverRecord(*row) for row in rows]

    def team_records(self) -> list[tuple[str, int, int, float]]:
        """(team, entries, wins, points)"""
        rows = self.conn.execute(
            """SELECT MAX(team), COUNT(*), SUM(position = 1 AND classified), SUM(points)
               FROM results GROUP BY team_id ORDER BY 3 DESC, 4 DESC, 1"""
        )
        return [tuple(row) for row in rows]

    def track_records(self) -> list[TrackRecord]:
        out = []
        for track_id, name, count in self.conn.execute(
            "SELECT track_id, MAX(track), COUNT(*) FROM races GROUP BY track_id ORDER BY 2"
        ).fetchall():
            lap = self.conn.execute(
                """SELECT best_lap, driver FROM results JOIN races ON races.id = race_id
                   WHERE track_id = ? AND best_lap IS NOT NULL ORDER BY best_lap LIMIT 1""",
                (track_id,),
            ).fetchone()
            top = self.conn.execute(
                """SELECT MAX(driver), COUNT(*) AS n FROM results JOIN races ON races.id = race_id
                   WHERE track_id = ? AND position = 1 GROUP BY driver_id ORDER BY n DESC, 1 LIMIT 1""",
                (track_id,),
            ).fetchone()
            if lap:
                out.append(TrackRecord(name, count, lap[0], lap[1], top[0] if top else "-", top[1] if top else 0))
        return out

    def drivers(self) -> list[tuple[str, str]]:
        """(id, name) of everybody who has ever started a race."""
        return [tuple(r) for r in self.conn.execute("SELECT driver_id, MAX(driver) FROM results GROUP BY 1 ORDER BY 2")]

    def head_to_head(self, a: str, b: str) -> HeadToHead:
        row: tuple[Any, ...] = self.conn.execute(
            """SELECT COUNT(*), SUM(x.position < y.position), SUM(y.position < x.position),
                      SUM(x.grid < y.grid), SUM(y.grid < x.grid), SUM(x.points), SUM(y.points)
               FROM results x JOIN results y ON x.race_id = y.race_id
               WHERE x.driver_id = ? AND y.driver_id = ?""",
            (a, b),
        ).fetchone()
        return HeadToHead(*(v or 0 for v in row))

    def recent(self, limit: int = 12) -> list[tuple[str, str, str, str]]:
        """(date, mode, track, winner), newest first."""
        rows = self.conn.execute(
            """SELECT played, mode, track, driver FROM races JOIN results ON race_id = id AND position = 1
               ORDER BY id DESC LIMIT ?""",
            (limit,),
        )
        return [tuple(r) for r in rows]
