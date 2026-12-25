"""Overtaking: how likely is an attacking car to get past in one mini-sector?"""

from __future__ import annotations

import math

from .models import Car, Instruction
from .track import Segment

MIN_GAP = 0.28  # closest two cars run on the road, seconds
ASSIST_GAP = 1.0  # the overtake aid opens within this gap


def pass_probability(attacker: Car, defender: Car, seg: Segment, opening_lap: bool = False) -> float:
    """Combines pace (tyres and modes included), circuit, skill, battery and team orders."""
    pace_delta = defender.loss - attacker.loss
    x = 1.35 * pace_delta - 3.55
    x += 0.022 * (attacker.entry.racecraft - defender.entry.racecraft)
    x += 0.012 * (attacker.entry.aggression - 60.0)
    x += 0.9 * (attacker.battery - defender.battery)
    if attacker.instruction is Instruction.PUSH:
        x += 0.5
    if defender.instruction is Instruction.DEFEND:
        x -= 0.9
    if attacker.tyre.compound.is_dry == defender.tyre.compound.is_dry:
        x += 1.2 * max(-0.5, min(0.5, defender.tyre.wear - attacker.tyre.wear))
    passing = seg.passing
    if opening_lap:  # cold tyres, cold brakes, warm heads
        x += 0.8
        passing = min(1.0, passing + 0.08)
    return passing / (1.0 + math.exp(-x))


def contact_probability(attacker: Car, defender: Car, opening_lap: bool) -> float:
    base = 0.0022 * (0.5 + attacker.entry.aggression / 100.0) * (1.6 - attacker.entry.racecraft / 125.0)
    if defender.instruction is Instruction.DEFEND:
        base *= 1.5
    return base * (1.6 if opening_lap else 1.0)
