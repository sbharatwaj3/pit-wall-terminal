"""User preferences, stored as JSON in the Pit Wall home folder."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .sim.loader import user_dir

SPEEDS = (1, 2, 4, 16)
DIFFICULTIES: dict[str, float] = {"Rookie": 0.35, "Pro": 0.7, "Legend": 1.0}


class Settings(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    theme: str = "midnight"
    units: Literal["metric", "imperial"] = "metric"
    speed: Literal[1, 2, 4, 16] = 4
    difficulty: Literal["Rookie", "Pro", "Legend"] = "Pro"
    accessible: bool = False  # high contrast plus symbols/words wherever colour carries meaning
    slow_on_events: bool = True  # drop to 1x when something big happens to you
    race_length: int = Field(default=50, ge=10, le=100)  # percent of full distance, career races

    @property
    def ai_skill(self) -> float:
        return DIFFICULTIES[self.difficulty]

    def temp(self, celsius: float) -> str:
        if self.units == "imperial":
            return f"{celsius * 9 / 5 + 32:.0f}°F"
        return f"{celsius:.0f}°C"

    def distance(self, km: float) -> str:
        return f"{km * 0.621371:.2f} mi" if self.units == "imperial" else f"{km:.2f} km"

    def speed_text(self, ms: float) -> str:
        return f"{ms * 2.23694:.0f} mph" if self.units == "imperial" else f"{ms * 3.6:.0f} km/h"

    def weight(self, kg: float) -> str:
        return f"{kg * 2.20462:.0f}lb" if self.units == "imperial" else f"{kg:.1f}kg"


def settings_path() -> Path:
    return user_dir() / "settings.json"


def write_atomic(path: Path, text: str) -> None:
    """Write via a temporary file so a crash can never leave half a file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_settings() -> Settings:
    """Read settings; a missing or damaged file quietly yields the defaults."""
    try:
        return Settings.model_validate_json(settings_path().read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValidationError):
        return Settings()


def save_settings(settings: Settings) -> None:
    write_atomic(settings_path(), settings.model_dump_json(indent=2))
