"""Plackett-Luce maths in numpy: sampling finishing orders and turning them into odds.

A race is drawn in two steps: each car retires with its own probability, then the survivors
are ranked by strength plus Gumbel noise, which is exactly the Plackett-Luce distribution.
Retired cars fill the places behind them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
IntArray = NDArray[np.int64]


def sample_positions(
    strength: Array, dnf: Array, sims: int, rng: np.random.Generator
) -> tuple[IntArray, NDArray[np.bool_]]:
    """(finishing position 1..n, retired) with shape (sims, n). ``strength``/``dnf`` may be per-simulation."""
    n = strength.shape[-1]
    noise = rng.gumbel(size=(sims, n))
    out = rng.random((sims, n)) < dnf
    # retirements rank behind every finisher, in random order among themselves
    score = np.where(out, -1e6 + noise, strength + noise)
    order = np.argsort(-score, axis=1)
    place = np.empty((sims, n), dtype=np.int64)
    np.put_along_axis(place, order, np.arange(1, n + 1)[None, :].repeat(sims, 0), axis=1)
    return place, out


def log_likelihood(strength: Array, order: list[int]) -> float:
    """Plackett-Luce log probability of an observed finishing order (indices, winner first)."""
    s = strength[order]
    tail = np.logaddexp.accumulate(s[::-1])[::-1]
    return float((s - tail).sum())


@dataclass(slots=True, frozen=True)
class RaceOdds:
    """Marginal probabilities for one race, one entry per car."""

    win: Array
    podium: Array
    points: Array
    dnf: Array
    expected: Array  # mean finishing position


def odds(strength: Array, dnf: Array, sims: int = 8000, seed: int = 0) -> RaceOdds:
    """Win odds are exact given who retires, so even 1-in-1000 chances come out smooth."""
    rng = np.random.default_rng(seed)
    place, out = sample_positions(strength, dnf, sims, rng)
    alive = np.where(out, 0.0, np.exp(strength - np.max(strength)))
    total = alive.sum(axis=1, keepdims=True)
    win = (alive / np.where(total > 0, total, 1.0)).mean(axis=0)
    return RaceOdds(win, (place <= 3).mean(axis=0), (place <= 10).mean(axis=0), dnf, place.mean(axis=0))
