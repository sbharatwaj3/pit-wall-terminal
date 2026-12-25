"""Career save files: JSON, versioned, migrated on load."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..settings import write_atomic
from ..sim.loader import user_dir
from .models import SCHEMA_VERSION, Career

Raw = dict[str, Any]


class SaveError(Exception):
    """A save file cannot be read (message is fit for display)."""


def _v1_to_v2(data: Raw) -> Raw:
    """v2 renamed ``money`` to ``cash`` and introduced driver morale and per-car parts."""
    for team in data["teams"]:
        team["cash"] = team.pop("money", 0.0)
        team.setdefault("parts", [{}, {}])
    for driver in data["drivers"]:
        driver.setdefault("morale", 65.0)
    return data


def _v2_to_v3(data: Raw) -> Raw:
    """v3 split the flat ``budget_cap`` into season rules and made weekends resumable."""
    data["rules"] = {"budget_cap": data.pop("budget_cap", 45.0)}
    data.setdefault("weekend", {})
    data.setdefault("offers_open", False)
    for team in data["teams"]:
        project = team.pop("project", None)  # one project at a time became a list
        team["projects"] = [project] if project else []
    return data


MIGRATIONS: dict[int, Callable[[Raw], Raw]] = {1: _v1_to_v2, 2: _v2_to_v3}


def migrate(data: Raw) -> Raw:
    """Bring raw save data up to the current schema, one version at a time."""
    version = data.get("version")
    if not isinstance(version, int) or version < 1:
        raise SaveError("not a career save file")
    if version > SCHEMA_VERSION:
        raise SaveError(f"made by a newer version of Pit Wall (schema {version})")
    while version < SCHEMA_VERSION:
        try:
            data = MIGRATIONS[version](data)
        except (KeyError, TypeError, AttributeError) as exc:
            raise SaveError(f"could not upgrade save from schema {version}") from exc
        version += 1
        data["version"] = version
    return data


def career_dir() -> Path:
    return user_dir() / "careers"


def save_path(name: str) -> Path:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "career"
    return career_dir() / f"{slug[:40]}.json"


def free_name(name: str) -> str:
    """A career name whose file does not exist yet, so a new career never overwrites an old one."""
    candidate, n = name, 2
    while save_path(candidate).exists():
        candidate = f"{name} {n}"
        n += 1
    return candidate


def save_career(career: Career, path: Path | None = None) -> Path:
    path = path or save_path(career.name)
    write_atomic(path, career.model_dump_json(indent=1))
    return path


def load_career(path: Path) -> Career:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise SaveError(f"cannot read {path.name}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise SaveError(f"{path.name} is damaged") from exc
    if not isinstance(data, dict):
        raise SaveError(f"{path.name} is not a career save file")
    try:
        return Career.model_validate(migrate(data))
    except ValidationError as exc:
        raise SaveError(f"{path.name} is damaged: {exc.error_count()} invalid fields") from exc


@dataclass(slots=True, frozen=True)
class SaveInfo:
    path: Path
    label: str
    error: str = ""


def list_saves() -> list[SaveInfo]:
    """Most recently played first. Broken files are listed with their problem, never hidden."""
    folder = career_dir()
    if not folder.is_dir():
        return []
    out = []
    for path in sorted(folder.glob("*.json"), key=lambda p: -p.stat().st_mtime):
        try:
            c = load_career(path)
            where = "season finished" if c.season_over else f"round {c.round + 1}/{len(c.calendar)}"
            out.append(SaveInfo(path, f"{c.name}: {c.player.name}, season {c.season}, {where}"))
        except SaveError as exc:
            out.append(SaveInfo(path, path.stem, str(exc)))
    return out
