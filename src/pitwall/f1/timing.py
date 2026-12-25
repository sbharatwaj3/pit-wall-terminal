"""Optional extras from the FastF1 library: tyre stints, weather, safety cars and track outlines.

Formula 1's own timing archive asks for an account since 2026, and we never sign in. The FastF1
project's public mirror still serves 2021 and 2022, which is what this module can add.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..settings import write_atomic
from .store import Store

MIRRORED = (2021, 2022)


def _degradation(laps: Any, base_lap: float) -> float | None:
    """Seconds lost per lap of tyre age within a stint, after allowing for fuel burning off."""
    good = laps[(laps["PitInTime"].isna()) & (laps["PitOutTime"].isna()) & (laps["TrackStatus"] == "1")]
    times = good["LapTime"].dt.total_seconds().to_numpy(dtype=float)
    age = good["TyreLife"].to_numpy(dtype=float)
    keep = np.isfinite(times) & np.isfinite(age) & (times < base_lap * 1.05)
    if keep.sum() < 6:
        return None
    slope = float(np.polyfit(age[keep], times[keep], 1)[0])
    return slope + 0.055  # a lighter car gains roughly this much every lap


def extract(season: int, round_: int, cache: Path, outline: bool) -> dict[str, Any]:
    """Everything useful from one race, as plain JSON data."""
    import fastf1

    logging.getLogger("fastf1").setLevel(logging.CRITICAL)
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    session = fastf1.get_session(season, round_, "R")
    session.load(laps=True, telemetry=outline, weather=True, messages=False)
    laps, weather = session.laps, session.weather_data
    ids = dict(zip(session.results["Abbreviation"], session.results["DriverId"], strict=True))
    base = float(laps["LapTime"].dt.total_seconds().min())
    stints = []
    for (code, number), group in laps.groupby(["Driver", "Stint"]):
        slope = _degradation(group, base)
        stints.append(
            {
                "driver": ids.get(code, str(code).lower()), "stint": int(number),
                "compound": str(group["Compound"].iloc[0]),
                "first_lap": int(group["LapNumber"].min()), "laps": len(group), "degradation": slope,
            }
        )  # fmt: skip
    status = "".join(str(x) for x in laps["TrackStatus"].dropna())
    out: dict[str, Any] = {
        "event_id": season * 100 + round_,
        "stints": stints,
        "rain_share": float(weather["Rainfall"].mean()),
        "wet": bool(laps["Compound"].isin(["INTERMEDIATE", "WET"]).mean() > 0.1),
        "air_temp": float(weather["AirTemp"].mean()),
        "track_temp": float(weather["TrackTemp"].mean()),
        "safety_car": "4" in status or "5" in status,
        "best_lap": base,
    }
    if outline:
        xy = laps.pick_fastest().get_pos_data()[["X", "Y"]].to_numpy(dtype=float)
        step = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
        grid = np.linspace(0.0, step[-1], 60, endpoint=False)
        out["outline"] = [
            [round(float(np.interp(g, step, xy[:, 0])), 1), round(float(-np.interp(g, step, xy[:, 1])), 1)]
            for g in grid
        ]
    return out


def add_to_store(store: Store, data: dict[str, Any]) -> None:
    event_id = data["event_id"]
    circuit = store.conn.execute("SELECT circuit_id FROM events WHERE event_id=?", (event_id,)).fetchone()[0]
    with store.conn:
        store.conn.executemany(
            "INSERT OR REPLACE INTO stints VALUES (?,?,?,?,?,?,?)",
            [
                (event_id, s["driver"], s["stint"], s["compound"], s["first_lap"], s["laps"], s["degradation"])
                for s in data["stints"]
            ],
        )
        store.conn.execute(
            "INSERT OR REPLACE INTO weather VALUES (?,?,?,?,?,?,?)",
            (
                event_id, int(data["wet"]), data["rain_share"], data["air_temp"], data["track_temp"],
                int(data["safety_car"]), "FastF1 mirror",
            ),
        )  # fmt: skip
        if "outline" in data:
            store.conn.execute("INSERT OR REPLACE INTO outlines VALUES (?,?)", (circuit, json.dumps(data["outline"])))


def fetch_timing(store: Store, folder: Path, offline: bool = False, log: Callable[[str], None] = lambda _: None) -> int:
    """Add timing extras for every mirrored race; returns how many races are available."""
    done = 0
    seen: set[str] = set()
    for season in MIRRORED:
        for event in store.events(season, season):
            path = folder / f"{event.id}.json"
            if not path.is_file():
                if offline:
                    continue
                try:
                    data = extract(season, event.round, folder / "fastf1", event.circuit not in seen)
                except Exception as exc:  # FastF1 raises many kinds; the extras are optional
                    log(f"{season} round {event.round}: no timing data ({type(exc).__name__})")
                    continue
                write_atomic(path, json.dumps(data))
            data = json.loads(path.read_text(encoding="utf-8"))
            if "outline" in data:
                seen.add(event.circuit)
            add_to_store(store, data)
            done += 1
            log(f"{season} round {event.round}: {event.name}")
    return done
