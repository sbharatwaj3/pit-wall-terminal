"""Loads the TOML game data, plus any user-supplied tracks and grid."""

from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError

from .specs import GridSpec, TrackSpec
from .track import Track

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class DataError(Exception):
    """A data file is missing, unreadable or fails validation."""


def user_dir() -> Path:
    """Where saves, settings, stats and custom content live (override: PITWALL_HOME)."""
    override = os.environ.get("PITWALL_HOME")
    return Path(override) if override else Path.home() / ".pitwall"


def parse_track(path: Path) -> TrackSpec:
    try:
        return TrackSpec.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError) as exc:
        raise DataError(f"bad track file {path}: {exc}") from exc


def parse_grid(path: Path) -> GridSpec:
    try:
        return GridSpec.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, ValidationError) as exc:
        raise DataError(f"bad grid file {path}: {exc}") from exc


@lru_cache(maxsize=1)
def _builtin_specs() -> dict[str, TrackSpec]:
    specs = [parse_track(p) for p in sorted((DATA_DIR / "tracks").glob("*.toml"))]
    return {s.id: s for s in sorted(specs, key=lambda s: (s.round, s.id))}


def track_specs(include_user: bool = True) -> dict[str, TrackSpec]:
    """All track specs in calendar order. User tracks follow; built-in ids win."""
    specs = dict(_builtin_specs())
    folder = user_dir() / "tracks"
    if include_user and folder.is_dir():
        for path in sorted(folder.glob("*.toml")):
            try:
                spec = parse_track(path)
            except DataError:
                continue  # one broken custom file must not stop the game; `pitwall check` reports it
            specs.setdefault(spec.id, spec)
    return specs


@lru_cache(maxsize=64)
def build_track(spec: TrackSpec) -> Track:
    return Track(spec)


def load_track(track_id: str) -> Track:
    specs = track_specs()
    if track_id not in specs:
        raise DataError(f"unknown track {track_id!r}")
    return build_track(specs[track_id])


@lru_cache(maxsize=4)
def _grid(path: Path) -> GridSpec:
    return parse_grid(path)


def builtin_grid() -> GridSpec:
    """The shipped grid. Challenges and the tutorial are designed around it."""
    return _grid(DATA_DIR / "grid.toml")


def load_grid() -> GridSpec:
    """The team/driver grid. A ``grid.toml`` in the user folder replaces the built-in one."""
    custom = user_dir() / "grid.toml"
    return _grid(custom if custom.is_file() else DATA_DIR / "grid.toml")
