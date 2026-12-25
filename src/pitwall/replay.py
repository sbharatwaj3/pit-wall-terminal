"""Replays: save a race as seed + decisions, then re-simulate it with free scrubbing."""

from __future__ import annotations

import json
import pickle
import re
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from .settings import write_atomic
from .sim.engine import Race
from .sim.loader import DataError, user_dir
from .sim.models import MAJOR_EVENTS, Decision, EventKind, RaceConfig, RaceEvent

REPLAY_VERSION = 1


class ReplayError(Exception):
    """The replay file cannot be used."""


@dataclass(slots=True, frozen=True)
class ReplayInfo:
    path: Path
    title: str
    track: str
    winner: str
    saved: str
    laps: int


def replay_dir() -> Path:
    return user_dir() / "replays"


def save_replay(race: Race, folder: Path | None = None, now: datetime | None = None) -> Path:
    """Write a finished race. Only inputs are stored; the fingerprint proves the re-run matches."""
    now = now or datetime.now()
    folder = folder or replay_dir()
    rows = race.classification()
    data = {
        "version": REPLAY_VERSION,
        "saved": now.isoformat(timespec="seconds"),
        "winner": rows[0].driver,
        "fingerprint": race.fingerprint(),
        "config": race.config.model_dump(mode="json"),
        "decisions": [d.to_json() for d in race.decisions],
    }
    stem = re.sub(r"[^a-z0-9]+", "-", f"{now:%Y%m%d-%H%M%S}-{race.track.id}").strip("-")
    path = folder / f"{stem}.json"
    n = 2
    while path.exists():
        path = folder / f"{stem}-{n}.json"
        n += 1
    write_atomic(path, json.dumps(data))
    return path


def _read(path: Path) -> dict[str, object]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReplayError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(data, dict) or data.get("version") != REPLAY_VERSION:
        raise ReplayError(f"{path.name} is not a version {REPLAY_VERSION} replay")
    return data


def load_replay(path: Path) -> tuple[RaceConfig, list[Decision], str]:
    data = _read(path)
    try:
        config = RaceConfig.model_validate(data["config"])
        raw = data["decisions"]
        assert isinstance(raw, list)
        decisions = [Decision.from_json(d) for d in raw]
    except (KeyError, ValueError, TypeError, IndexError, AssertionError, ValidationError, DataError) as exc:
        raise ReplayError(f"{path.name} is damaged: {exc}") from exc
    return config, decisions, str(data.get("fingerprint", ""))


def list_replays(folder: Path | None = None) -> list[ReplayInfo]:
    """Newest first; unreadable files are skipped."""
    out = []
    for path in sorted((folder or replay_dir()).glob("*.json"), reverse=True):
        try:
            data = _read(path)
            config = data["config"]
            assert isinstance(config, dict)
            out.append(
                ReplayInfo(
                    path,
                    str(config.get("title") or "Race"),
                    str(config["track"]["name"]),
                    str(data["winner"]),
                    str(data["saved"]),
                    int(config["laps"]),
                )
            )
        except (ReplayError, KeyError, TypeError, ValueError, AssertionError):
            continue
    return out


class ReplayPlayer:
    """Random access to any moment of a race, via one checkpoint per lap."""

    def __init__(self, config: RaceConfig, decisions: list[Decision], fingerprint: str = "") -> None:
        race = Race(config, decisions)
        self._times: list[float] = [0.0]
        self._states: list[bytes] = [pickle.dumps(race)]
        lap = 0
        while not race.finished:
            race.run_until(race.time + 20.0)
            if race.leader_lap > lap and not race.finished:
                lap = race.leader_lap
                self._times.append(race.time)
                self._states.append(pickle.dumps(race))
        self.end = race.time
        self.finale = race
        self.events: list[RaceEvent] = [e for e in race.events if e.kind in MAJOR_EVENTS]
        self.matches = not fingerprint or fingerprint == race.fingerprint()
        self.race = self.seek(0.0)

    def seek(self, time: float) -> Race:
        """Race state at ``time`` (clamped). Also becomes the current race."""
        time = min(max(0.0, time), self.end)
        n = bisect_right(self._times, time) - 1
        race: Race = pickle.loads(self._states[n])  # our own in-memory checkpoint, never file data
        race.run_until(time)
        self.race = race
        return race

    def seek_lap(self, lap: int) -> Race:
        """Jump to the moment the leader starts ``lap`` (1-based)."""
        if lap <= 1:
            return self.seek(0.0)
        starts = [c.times[(lap - 1) * 24 - 1] for c in self.finale.cars if len(c.times) >= (lap - 1) * 24]
        return self.seek(min(starts) if starts else self.end)

    def next_event(self, after: float) -> RaceEvent | None:
        return next((e for e in self.events if e.time > after + 6.0), None)

    def previous_event(self, before: float) -> RaceEvent | None:
        return next((e for e in reversed(self.events) if e.time < before - 1.0 and e.kind is not EventKind.START), None)
