"""Track geometry and the lap-speed profile derived from it.

A track is authored as a closed loop of control points. We smooth it with a spline, work
out how fast a reference car can go at every point (cornering, traction and braking
limits) and cut the lap into mini-sectors of roughly equal *time*. The race engine works
on mini-sectors; the map uses the same samples, so dots slow down in real corners.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .specs import TrackSpec

SAMPLES = 480
SEGS_PER_SECTOR = 8
N_SEGS = SEGS_PER_SECTOR * 3
V_MAX = 90.0  # m/s, reference car on an endless straight

FloatArray = NDArray[np.float64]


@dataclass(slots=True, frozen=True)
class Segment:
    """One mini-sector: the unit of work for the race engine."""

    index: int
    sector: int
    start: float  # lap-distance fraction
    end: float
    base: float  # reference time in seconds
    share: float  # base / reference lap time
    power: float  # 0-1, how much engine power matters
    aero: float  # 0-1, how much downforce matters
    zone: bool  # overtake assist available
    passing: float  # 0-1, how passable this piece of road is


@dataclass(slots=True, frozen=True)
class Corner:
    number: int
    name: str
    at: float  # lap-distance fraction of the apex
    speed: float  # m/s at the apex
    direction: str  # "left" / "right"

    @property
    def kind(self) -> str:
        return "slow" if self.speed < 36 else "medium" if self.speed < 58 else "fast"


@dataclass(slots=True, frozen=True)
class Straight:
    start: float
    end: float
    length_m: float


def smooth_loop(points: list[tuple[float, float]], samples: int = SAMPLES) -> tuple[FloatArray, FloatArray]:
    """Closed centripetal Catmull-Rom spline, resampled to equal arc length."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    pieces = []
    for i in range(n):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        t1 = math.sqrt(max(float(np.hypot(*(p1 - p0))), 1e-6))
        t2 = t1 + math.sqrt(max(float(np.hypot(*(p2 - p1))), 1e-6))
        t3 = t2 + math.sqrt(max(float(np.hypot(*(p3 - p2))), 1e-6))
        t = np.linspace(t1, t2, 24, endpoint=False)[:, None]
        a1 = (t1 - t) / t1 * p0 + t / t1 * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / t2 * a1 + t / t2 * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        pieces.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    raw = np.vstack([*pieces, pieces[0][:1]])
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(raw, axis=0).T))])
    grid = np.linspace(0.0, dist[-1], samples, endpoint=False)
    return np.interp(grid, dist, raw[:, 0]), np.interp(grid, dist, raw[:, 1])


def _curvature(xs: FloatArray, ys: FloatArray) -> FloatArray:
    """Signed curvature, lightly smoothed (positive = right-hander, y pointing down)."""
    dx = (np.roll(xs, -2) - np.roll(xs, 2)) / 4
    dy = (np.roll(ys, -2) - np.roll(ys, 2)) / 4
    ddx = (np.roll(xs, -2) - 2 * xs + np.roll(xs, 2)) / 4
    ddy = (np.roll(ys, -2) - 2 * ys + np.roll(ys, 2)) / 4
    k = (dx * ddy - dy * ddx) / np.maximum((dx**2 + dy**2) ** 1.5, 1e-9)
    return np.asarray((np.roll(k, 1) + 2 * k + np.roll(k, -1)) / 4, dtype=float)


def _speed_profile(kappa: FloatArray, ds: float, grip: float = 1.0) -> FloatArray:
    """Classic three-pass lap simulation: corner limit, then traction, then braking."""
    k = np.maximum(np.abs(kappa), 1e-6)
    # lateral grip = 17 + 0.004 v^2 (downforce); solve v^2 * k = grip
    limit = np.sqrt(17.0 * grip / np.maximum(k - 0.004 * grip, 1e-4))
    v = np.minimum(limit, V_MAX)
    n = len(v)
    for _ in range(2):  # two laps so the profile is periodic
        for i in range(n):
            prev = float(v[i - 1])
            accel = 11.5 * (1.0 - (prev / (V_MAX * 1.03)) ** 2)
            v[i] = min(float(v[i]), math.sqrt(prev * prev + 2 * accel * ds))
        for i in range(n - 1, -1, -1):
            nxt = float(v[(i + 1) % n])
            v[i] = min(float(v[i]), math.sqrt(nxt * nxt + 2 * 36.0 * ds))
    return v


def in_zone(start: float, end: float, at: float) -> bool:
    return start <= at <= end if start <= end else at >= start or at <= end


class Track:
    """Runtime track: geometry, corners, straights and mini-sectors. Treat as immutable."""

    def __init__(self, spec: TrackSpec) -> None:
        self.spec = spec
        self.id = spec.id
        self.name = spec.name
        self.xs, self.ys = smooth_loop(spec.layout.points)
        metres = spec.length_km * 1000.0
        self.ds = metres / SAMPLES
        self.bounds = (  # x min, y min, x max, y max
            float(np.min(self.xs)),
            float(np.min(self.ys)),
            float(np.max(self.xs)),
            float(np.max(self.ys)),
        )
        step = float(np.hypot(self.xs[1] - self.xs[0], self.ys[1] - self.ys[0]))
        self.kappa = _curvature(self.xs, self.ys) * step / self.ds
        self.speed = _speed_profile(self.kappa, self.ds, spec.grip)
        times = self.ds / self.speed
        self.base_lap = float(times.sum())
        self._cum = np.concatenate([[0.0], np.cumsum(times)])  # time at the start of each sample
        self.segments = self._cut_segments()
        self.corners = self._find_corners()
        self.straights = self._find_straights()

    # -- construction -------------------------------------------------------------------
    def _time_at(self, frac: float) -> float:
        return float(np.interp(frac * SAMPLES, np.arange(SAMPLES + 1), self._cum))

    def _dist_at(self, time: float) -> float:
        return float(np.interp(time, self._cum, np.arange(SAMPLES + 1))) / SAMPLES

    def _cut_segments(self) -> list[Segment]:
        s1, s2 = self.spec.sector_splits
        bounds: list[float] = []
        for lo, hi in ((0.0, s1), (s1, s2), (s2, 1.0)):
            t0, t1 = self._time_at(lo), self._time_at(hi)
            bounds += [self._dist_at(t0 + (t1 - t0) * i / SEGS_PER_SECTOR) for i in range(SEGS_PER_SECTOR)]
        bounds.append(1.0)
        segments = []
        for i in range(N_SEGS):
            lo, hi = bounds[i], bounds[i + 1]
            base = self._time_at(hi) - self._time_at(lo)
            a, b = int(lo * SAMPLES), max(int(hi * SAMPLES), int(lo * SAMPLES) + 1)
            v = self.speed[a:b]
            curved = np.abs(self.kappa[a:b]) > 0.004
            full = float(np.mean(v > 0.72 * V_MAX))
            fast_corner = float(np.mean(curved & (v > 42)))
            slow_corner = float(np.mean(v < 42))
            mid = (lo + hi) / 2
            zone = any(in_zone(z.start, z.end, mid) for z in self.spec.overtake_zones)
            # heavy braking at the end of the segment, or into the next one, opens the door
            tail = self.speed[a : b + 12] if b + 12 <= SAMPLES else np.roll(self.speed, 40)[a + 40 - SAMPLES :]
            braking = max(0.0, float(np.max(v) - np.min(tail))) / V_MAX
            passing = min(1.0, (0.06 + 0.55 * braking + (0.40 if zone else 0.0)) * (0.10 + 1.15 * self.spec.overtaking))
            segments.append(
                Segment(
                    index=i,
                    sector=i // SEGS_PER_SECTOR,
                    start=lo,
                    end=hi,
                    base=base,
                    share=base / self.base_lap,
                    power=0.25 + 0.75 * full,
                    aero=min(1.0, 0.25 + 0.75 * fast_corner + 0.35 * slow_corner),
                    zone=zone,
                    passing=passing,
                )
            )
        return segments

    def _find_corners(self) -> list[Corner]:
        bent = np.abs(self.kappa) > 0.0045
        sign = np.sign(self.kappa)
        names = self.spec.layout.corner_names
        apexes: list[tuple[int, float]] = []
        i = 0
        while i < SAMPLES:
            if not bent[i]:
                i += 1
                continue
            j = i
            while j + 1 < SAMPLES and bent[j + 1] and sign[j + 1] == sign[i]:
                j += 1
            apex = i + int(np.argmin(self.speed[i : j + 1]))
            if j - i >= 3 and self.speed[apex] < 0.93 * V_MAX:
                apexes.append((apex, float(sign[i])))
            i = j + 1
        corners: list[Corner] = []
        for n, (apex, direction) in enumerate(apexes):
            name = names[n * len(names) // len(apexes)] if names else ""
            if not name or any(c.name == name for c in corners):
                name = f"Turn {n + 1}"
            side = "right" if direction > 0 else "left"
            corners.append(Corner(n + 1, name, apex / SAMPLES, float(self.speed[apex]), side))
        return corners

    def _find_straights(self) -> list[Straight]:
        flat = np.abs(self.kappa) < 0.0025
        if flat.all():
            return [Straight(0.0, 1.0, self.spec.length_km * 1000)]
        offset = int(np.argmin(flat))  # begin the scan inside a corner so none is cut in two
        rolled = np.roll(flat, -offset)
        out = []
        i = 0
        while i < SAMPLES:
            if rolled[i]:
                j = i
                while j + 1 < SAMPLES and rolled[j + 1]:
                    j += 1
                length = (j - i + 1) * self.ds
                if length >= 250:
                    out.append(Straight(((i + offset) % SAMPLES) / SAMPLES, ((j + offset) % SAMPLES) / SAMPLES, length))
                i = j
            i += 1
        return out

    # -- queries ------------------------------------------------------------------------
    @property
    def laps(self) -> int:
        return self.spec.laps

    @property
    def top_speed(self) -> float:
        return float(np.max(self.speed))

    def lap_fraction(self, seg_index: int, frac: float) -> float:
        """Lap-distance fraction for a car ``frac`` of the way (in time) through a segment."""
        seg = self.segments[seg_index]
        start = self._time_at(seg.start)
        return min(self._dist_at(start + seg.base * min(max(frac, 0.0), 1.0)), 0.999999)

    def position(self, lap_fraction: float) -> tuple[float, float]:
        i = (lap_fraction % 1.0) * SAMPLES
        a = int(i) % SAMPLES
        b = (a + 1) % SAMPLES
        f = i - int(i)
        return (
            float(self.xs[a] * (1 - f) + self.xs[b] * f),
            float(self.ys[a] * (1 - f) + self.ys[b] * f),
        )

    def nearest_corner(self, lap_fraction: float) -> Corner | None:
        if not self.corners:
            return None
        return min(self.corners, key=lambda c: min(abs(c.at - lap_fraction), 1 - abs(c.at - lap_fraction)))


def self_intersections(xs: FloatArray, ys: FloatArray, stride: int = 4) -> int:
    """How many times the racing line crosses itself (0 for a sane circuit)."""
    x, y = xs[::stride], ys[::stride]
    n = len(x)
    ax, ay, bx, by = x, y, np.roll(x, -1), np.roll(y, -1)

    def side(
        px: FloatArray, py: FloatArray, qx: FloatArray, qy: FloatArray, r: FloatArray, s: FloatArray
    ) -> FloatArray:
        return np.asarray((qx - px) * (s - py) - (qy - py) * (r - px))

    a = side(ax[:, None], ay[:, None], bx[:, None], by[:, None], ax[None], ay[None])
    b = side(ax[:, None], ay[:, None], bx[:, None], by[:, None], bx[None], by[None])
    hit = (a * b < 0) & ((a * b < 0).T)
    i, j = np.nonzero(hit)
    gap = np.abs(i - j)
    return int(np.sum((gap > 1) & (gap < n - 1)) // 2)
