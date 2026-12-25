"""From model strengths to a Pit Wall race, and back.

The engine produces its own spread of results from tyres, traffic, safety cars and luck. The
constants below translate one unit of model strength into seconds per lap and add race-day form
noise so that a field of AI-run cars reproduces the fast sampler's odds. They are fitted by
simulation (``fit_bridge``) and checked by a statistical test, so watching a race does not
change who is likely to win it.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..sim.engine import Race
from ..sim.models import Entry, RaceConfig
from ..sim.specs import ClimateSpec, LayoutSpec, TrackSpec, ZoneSpec
from ..sim.track import Track
from ..sim.trackgen import generate_track
from .features import RaceRows, circuit_traits
from .net import Prediction
from .points import rules_for
from .store import Entrant, Event, Store

Array = NDArray[np.float64]

SECONDS_PER_STRENGTH = 0.45  # s/lap between two cars one strength unit apart
FORM_NOISE = 0.65  # s/lap, standard deviation of a car's race-day form
# s/lap from pole to the back: the engine already rewards track position, and so does the model
GRID_RELIEF = 1.2

TEAM_COLORS = {
    "mercedes": "#27f4d2", "red_bull": "#4a78d0", "ferrari": "#e8313f", "mclaren": "#ff8a1f", "williams": "#64a7ff",
    "haas": "#c9ced4", "faenza": "#7aa0ff", "enstone": "#ff87bc", "silverstone": "#2fa07e", "hinwil": "#52e252",
    "cadillac": "#d9c27a", "leafield": "#4fae5b", "banbury": "#e0564f", "hrt": "#b9a27a",
}  # fmt: skip
FALLBACK_COLORS = ("#d08cff", "#8be0c2", "#e6b56b", "#9fb2c8")


def team_color(lineage: str) -> str:
    return TEAM_COLORS.get(lineage) or FALLBACK_COLORS[sum(map(ord, lineage)) % len(FALLBACK_COLORS)]


# -- circuits -----------------------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class CircuitFacts:
    """What the database knows about a circuit, for building its simulated twin."""

    name: str
    place: str
    outline: tuple[tuple[float, float], ...] | None
    best_lap: float | None
    pit_lane: float | None
    degradation: float | None
    passing: float
    wet_rate: float
    air: float
    track: float
    laps: int


def circuit_facts(store: Store, circuit: str) -> CircuitFacts:
    conn = store.conn
    name, locality, country = store.circuits().get(circuit, (circuit, "", ""))
    row = conn.execute("SELECT points FROM outlines WHERE circuit_id=?", (circuit,)).fetchone()

    def one(sql: str) -> tuple[Any, ...]:
        row: tuple[Any, ...] = conn.execute(sql, (circuit,)).fetchone()
        return row

    best = (
        one(
            "SELECT MIN(fastest_lap_ms) FROM results JOIN events USING (event_id) "
            "WHERE circuit_id=? AND session='race' AND season>=2022"
        )[0]
        or one(
            "SELECT MIN(fastest_lap_ms) FROM results JOIN events USING (event_id) WHERE circuit_id=? AND season>=2017"
        )[0]
    )
    lane = [
        r[0]
        for r in conn.execute(
            "SELECT duration_ms FROM pit_stops JOIN events USING (event_id) WHERE circuit_id=? AND season>=2018 "
            "AND duration_ms BETWEEN 14000 AND 40000",
            (circuit,),
        )
    ]
    slope = one(
        "SELECT AVG(MAX(-0.05, MIN(0.3, degradation))) FROM stints JOIN events USING (event_id) "
        "WHERE circuit_id=? AND degradation IS NOT NULL AND laps >= 8"
    )[0]
    moved = one(
        "SELECT AVG(ABS(grid - classified)) FROM results JOIN events USING (event_id) "
        "WHERE circuit_id=? AND session='race' AND season>=2014 AND grid > 0 AND classified IS NOT NULL"
    )[0]
    wet, races, air, track = one(
        "SELECT SUM(wet), COUNT(*), AVG(air_temp), AVG(track_temp) "
        "FROM weather JOIN events USING (event_id) WHERE circuit_id=?"
    )
    laps = one("SELECT MAX(laps) FROM results JOIN events USING (event_id) WHERE circuit_id=? AND season>=2014")[0]
    return CircuitFacts(
        name,
        locality or country,
        tuple((float(x), float(y)) for x, y in json.loads(row[0])) if row else None,
        best / 1000.0 if best else None,
        float(np.median(lane)) / 1000.0 if len(lane) >= 10 else None,
        slope,
        float(moved or 3.2),
        ((wet or 0) + 0.8) / (races + 6.0),
        float(air or 23.0),
        float(track or 34.0),
        int(laps or round(305 / circuit_traits().get(circuit, (0, 5.2, 0))[1])),
    )


def _fit_grip(raw: dict[str, object], target: float | None) -> float:
    """Cornering grip that gives the reference car a realistic lap time."""
    if target is None:
        return 1.0
    lo, hi = 0.35, 1.5
    for _ in range(12):
        mid = (lo + hi) / 2
        lap = Track(TrackSpec.model_validate({**raw, "grip": round(mid, 3)})).base_lap
        lo, hi = (mid, hi) if lap > target else (lo, mid)
    return round((lo + hi) / 2, 3)


@lru_cache(maxsize=64)
def track_spec(circuit: str, facts: CircuitFacts) -> TrackSpec:
    """The engine's version of a real circuit. Without a recorded outline the shape is invented."""
    street, length, _ = circuit_traits().get(circuit, (0.0, 5.2, 16.0))
    if facts.outline is not None:
        xs = [p[0] for p in facts.outline]
        ys = [p[1] for p in facts.outline]
        size = max(max(xs) - min(xs), max(ys) - min(ys)) / 100.0
        points = [(round((x - min(xs)) / size, 2), round((y - min(ys)) / size, 2)) for x, y in facts.outline]
        note = "Shape traced from real car positions."
    else:
        points = list(generate_track(sum(map(ord, circuit)), "street" if street else None).spec.layout.points)
        note = "Stylised shape: no position data available for this circuit."
    # passing: places changed per car in past races, from about 2 (Monaco) to about 5
    overtaking = float(np.clip((facts.passing - 1.8) / 3.2, 0.1, 0.95))
    pit = float(np.clip((facts.pit_lane or 23.0) - 2.5, 15.0, 32.0))
    wear = 1.0 if facts.degradation is None else float(np.clip(0.75 + 4.0 * facts.degradation, 0.75, 1.25))
    raw: dict[str, object] = {
        "id": f"f1_{circuit}",
        "name": facts.name,
        "location": facts.place or facts.name,
        "style": "street" if street else "circuit",
        "description": note,
        "length_km": length,
        "laps": facts.laps,
        "pit_loss_s": round(pit, 1),
        "abrasion": round(wear, 2),
        "overtaking": round(overtaking, 2),
        "evolution": 0.4,
        "sector_splits": (0.33, 0.66),
        "climate": ClimateSpec(
            air_temp=round(facts.air, 1),
            track_temp=round(facts.track, 1),
            rain_chance=round(min(facts.wet_rate, 0.6), 2),
        ),
        "layout": LayoutSpec(points=points),
    }
    spec = TrackSpec.model_validate({**raw, "grip": _fit_grip(raw, facts.best_lap)})
    longest = sorted(Track(spec).straights, key=lambda s: -s.length_m)[:2]
    zones = [ZoneSpec(start=round((s.start + 0.015) % 1.0, 3), end=round((s.end + 0.01) % 1.0, 3)) for s in longest]
    # Monaco has no real straight; the assist zone still sits on the start/finish stretch
    return spec.model_copy(update={"overtake_zones": zones or [ZoneSpec(start=0.96, end=0.04)]})


# -- the field ---------------------------------------------------------------------------------------------


@dataclass(slots=True, frozen=True)
class Names:
    """Display names from the database."""

    drivers: dict[str, tuple[str, str, int]]  # id -> (name, code, number)
    teams: dict[str, str]

    @classmethod
    def load(cls, store: Store) -> Names:
        return cls(
            {k: (d.name, d.code, d.number) for k, d in store.drivers().items()},
            {k: v[0] for k, v in store.teams().items()},
        )

    def driver(self, key: str) -> str:
        return self.drivers.get(key, (key.replace("_", " ").title(), "", 0))[0]

    def code(self, key: str) -> str:
        return self.drivers.get(key, ("", key[:3].upper(), 0))[1] or key[:3].upper()

    def team(self, key: str) -> str:
        return self.teams.get(key, key.replace("_", " ").title())


def grid_order(entrants: list[Entrant]) -> list[int]:
    """Row indices from pole to the pit lane."""
    return sorted(range(len(entrants)), key=lambda i: (entrants[i].grid or 99, entrants[i].driver))


def race_config(
    race: RaceRows,
    prediction: Prediction,
    track: TrackSpec,
    names: Names,
    seed: int,
    team: str | None = None,
    distance: float = 1.0,
    difficulty: float = 0.75,
    scale: float | None = None,
    noise: float | None = None,
    relief: float | None = None,
) -> RaceConfig:
    """An engine race whose outcome odds follow ``prediction``. ``team`` puts a human on that pit wall."""
    scale = SECONDS_PER_STRENGTH if scale is None else scale
    noise = FORM_NOISE if noise is None else noise
    relief = GRID_RELIEF if relief is None else relief
    order = grid_order(race.entrants)
    strength = prediction.strength
    pace = scale * (strength - float(np.mean(strength)))
    pace[order] += relief * (np.arange(len(order)) / max(len(order) - 1, 1) - 0.5)
    entries = []
    codes: set[str] = set()
    for i in order:
        e = race.entrants[i]
        unknown = (names.driver(e.driver), names.code(e.driver), 0)
        name, code, number = names.drivers.get(e.driver, unknown)
        while code in codes:
            code = code[:2] + chr(65 + (ord(code[2]) - 64) % 26)
        codes.add(code)
        entries.append(
            Entry(
                driver_id=e.driver, driver=name, code=code, number=number, team_id=e.team, team=names.team(e.team),
                color=team_color(e.lineage),
                # identical ratings: everything the model knows is in the pace offset and the retirement risk
                power=85.0, aero=85.0, reliability=85.0, pit_crew=82.0, pace=85.0, consistency=85.0,
                tyre_management=85.0, aggression=60.0, wet_skill=80.0, racecraft=82.0,
                setup=round(float(pace[i]), 4), dnf_risk=round(float(prediction.dnf[i]), 4), form_noise=noise,
            )
        )  # fmt: skip
    rules = rules_for(race.event.season, race.event.round)
    laps = max(10, round(track.laps * distance))
    return RaceConfig(
        track=track,
        entries=entries,
        seed=seed,
        laps=laps,
        controlled=[k for k, e in enumerate(entries) if team is not None and e.team_id == team],
        difficulty=difficulty,
        title=f"{race.event.season} {race.event.name}",
        points=list(rules.race),
        fastest_lap_points=rules.fastest_lap,
    )


def engine_places(config: RaceConfig, runs: int, seed: int = 0) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """(positions, retired) by grid slot over many AI-only races."""
    rng = random.Random(seed)
    place = np.zeros((runs, len(config.entries)), dtype=np.int64)
    out = np.zeros_like(place, dtype=bool)
    for k in range(runs):
        race = Race(config.model_copy(update={"seed": rng.getrandbits(31), "controlled": []})).run()
        for row in race.classification():
            place[k, row.car] = row.position
            out[k, row.car] = row.time is None
    return place, out


def finished_event(event: Event, race: Race) -> Event:
    """Write an engine result into a copy of the event, in the database's terms."""
    grid = {e.driver_id: i + 1 for i, e in enumerate(race.config.entries)}
    fastest = race.cars[race.fastest[1]].entry.driver_id if race.fastest else None
    rows = {r.driver_id: r for r in race.classification()}
    entrants = []
    for e in event.entrants:
        r = rows[e.driver]
        classified = r.position if r.time is not None else None
        entrants.append(
            Entrant(
                e.driver, e.team, e.lineage, grid[e.driver], e.quali, e.quali_gap, r.position, classified,
                "finished" if classified else "retired", r.points, e.sprint_position, e.sprint_points,
                e.driver == fastest,
            )
        )  # fmt: skip
    return Event(
        event.season, event.round, event.name, event.circuit, event.date, event.sprint, entrants, laps=race.config.laps
    )
