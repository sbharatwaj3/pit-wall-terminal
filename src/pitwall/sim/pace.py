"""How ratings turn into lap time. One place to tune how spread out the field is."""

from __future__ import annotations

from collections.abc import Iterable

from .track import Segment

# seconds per lap lost for each rating point below 100
DRIVER = 0.026
POWER = 0.037
AERO = 0.042


def driver_loss(pace: float) -> float:
    return DRIVER * (100.0 - pace)


def car_loss(seg: Segment, power: float, aero: float) -> float:
    """s/lap equivalent of the car's deficit on this piece of road."""
    return POWER * (100.0 - power) * seg.power + AERO * (100.0 - aero) * seg.aero


def car_lap_loss(segments: Iterable[Segment], power: float, aero: float) -> float:
    return sum(s.share * car_loss(s, power, aero) for s in segments)
