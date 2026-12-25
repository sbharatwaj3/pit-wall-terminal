"""Fuel, engine modes and the hybrid battery."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

SECONDS_PER_KG = 0.030  # lap time cost of carrying one kilogram
KG_PER_KM = 0.335  # reference burn at standard modes
RESERVE = 1.03  # teams start slightly over the reference requirement
VAPOUR = 0.35  # laps a car can limp on after the gauge reads zero
VAPOUR_LOSS = 7.0  # s/lap lost while limping


class EngineMode(StrEnum):
    PUSH = "push"
    STANDARD = "standard"
    CONSERVE = "conserve"


class FuelMode(StrEnum):
    RICH = "rich"
    NORMAL = "normal"
    SAVE = "save"


@dataclass(slots=True, frozen=True)
class ModeEffect:
    pace: float  # s/lap (negative = faster)
    burn: float  # fuel multiplier
    stress: float  # mechanical failure multiplier


ENGINE: dict[EngineMode, ModeEffect] = {
    EngineMode.PUSH: ModeEffect(-0.28, 1.05, 2.6),
    EngineMode.STANDARD: ModeEffect(0.0, 1.0, 1.0),
    EngineMode.CONSERVE: ModeEffect(0.38, 0.96, 0.35),
}
FUEL: dict[FuelMode, ModeEffect] = {
    FuelMode.RICH: ModeEffect(-0.12, 1.06, 1.1),
    FuelMode.NORMAL: ModeEffect(0.0, 1.0, 1.0),
    FuelMode.SAVE: ModeEffect(0.34, 0.88, 0.95),
}


def lap_burn(length_km: float) -> float:
    """Reference fuel used per lap, in kilograms."""
    return KG_PER_KM * length_km


def start_fuel(length_km: float, laps: int) -> float:
    return lap_burn(length_km) * laps * RESERVE


def segment_burn(
    length_km: float, share: float, engine: EngineMode, fuel: FuelMode, speed_factor: float = 1.0
) -> float:
    """Fuel for a slice of a lap. ``speed_factor`` < 1 models slow running behind a safety car."""
    return lap_burn(length_km) * share * ENGINE[engine].burn * FUEL[fuel].burn * speed_factor


def weight_loss(fuel_kg: float) -> float:
    return SECONDS_PER_KG * max(0.0, fuel_kg)


def laps_of_fuel(fuel_kg: float, length_km: float, engine: EngineMode, fuel: FuelMode) -> float:
    return fuel_kg / (lap_burn(length_km) * ENGINE[engine].burn * FUEL[fuel].burn)


# Battery: fraction of a full charge gained per normal lap, and spent per lap of deployment.
HARVEST = 0.42
DEPLOY = 0.75
DEPLOY_GAIN = 0.32  # s/lap while deploying
