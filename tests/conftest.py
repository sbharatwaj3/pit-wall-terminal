from __future__ import annotations

import os
from pathlib import Path

import pytest
from hypothesis import settings

from pitwall.sim.engine import Race
from pitwall.sim.loader import load_grid, track_specs
from pitwall.sim.models import RaceConfig, default_entries

settings.register_profile("fast", max_examples=25, deadline=None)
settings.load_profile("fast")

TRACK_IDS = list(track_specs(include_user=False))


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No test may touch the real save folder."""
    home = tmp_path / "home"
    monkeypatch.setenv("PITWALL_HOME", str(home))
    return home


def make_config(track: str = "meridian_park", seed: int = 1, laps: int = 12, **kw: object) -> RaceConfig:
    spec = track_specs(include_user=False)[track]
    kw.setdefault("weather", "dry")
    return RaceConfig(track=spec, entries=default_entries(load_grid()), seed=seed, laps=laps, **kw)  # type: ignore[arg-type]


@pytest.fixture
def config() -> RaceConfig:
    return make_config()


@pytest.fixture(scope="session")
def full_race() -> Race:
    """One finished full-distance race shared by read-only tests."""
    os.environ.setdefault("PITWALL_HOME", "/nonexistent-pitwall-home")
    return Race(make_config(track="samaar", seed=11, laps=57)).run()
