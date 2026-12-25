"""Championship points."""

from __future__ import annotations

from collections.abc import Sequence

POINTS = (20, 16, 13, 11, 9, 7, 5, 3, 2, 1)
FASTEST_LAP_POINT = 1


def points_for(
    position: int,
    classified: bool = True,
    fastest_lap: bool = False,
    table: Sequence[float] = POINTS,
    bonus: float = FASTEST_LAP_POINT,
) -> float:
    """Points for a finishing position. The fastest-lap bonus needs a points finish."""
    if not classified or not 1 <= position <= len(table):
        return 0.0
    return table[position - 1] + (bonus if fastest_lap and position <= 10 else 0)
