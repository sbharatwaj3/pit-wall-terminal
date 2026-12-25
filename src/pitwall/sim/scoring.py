"""Championship points."""

from __future__ import annotations

POINTS = (20, 16, 13, 11, 9, 7, 5, 3, 2, 1)
FASTEST_LAP_POINT = 1


def points_for(position: int, classified: bool = True, fastest_lap: bool = False, scale: float = 1.0) -> float:
    """Points for a finishing position. The fastest-lap bonus needs a points finish."""
    if not classified or not 1 <= position <= len(POINTS):
        return 0.0
    return (POINTS[position - 1] + (FASTEST_LAP_POINT if fastest_lap else 0)) * scale
