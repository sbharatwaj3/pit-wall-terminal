"""Weather: rain fronts that sweep across the sectors, standing water and a drying line.

The whole rain timeline is drawn up front from the seed, so nothing a player does can
change the weather. Forecasts are deliberately noisy views of that timeline.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

STEP = 5.0  # seconds between water-level updates


@dataclass(slots=True, frozen=True)
class Front:
    start: float  # seconds after the race start, at the first sector it reaches
    duration: float
    peak: float  # 0-1 rain intensity
    lag: tuple[float, float, float]  # arrival delay per sector

    def intensity(self, t: float, sector: int) -> float:
        x = (t - self.start - self.lag[sector]) / self.duration
        if x <= 0.0 or x >= 1.0:
            return 0.0
        return self.peak * min(1.0, 5.0 * x, 3.0 * (1.0 - x))


@dataclass(slots=True, frozen=True)
class ForecastPoint:
    minutes: float  # minutes from the time of issue
    chance: float  # 0-1 displayed probability of rain
    intensity: float  # expected intensity if it does rain


@dataclass(slots=True)
class Weather:
    air_temp: float
    track_temp: float
    fronts: list[Front]
    forecast_seed: int
    now: float = 0.0
    water: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # off the racing line
    line: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # on the racing line

    # -- truth --------------------------------------------------------------------------
    def rain(self, t: float, sector: int) -> float:
        total = 0.0
        for front in self.fronts:
            total += front.intensity(t, sector)
        return min(1.0, total)

    def raining(self) -> bool:
        return any(self.rain(self.now, s) > 0.02 for s in range(3))

    def mean_water(self) -> float:
        return sum(self.line) / 3.0

    @property
    def is_wet(self) -> bool:
        return max(self.line) > 0.08

    def current_track_temp(self) -> float:
        return self.track_temp - 9.0 * min(1.0, max(self.water) * 2.0)

    def advance(self, t: float, traffic: float = 1.0) -> None:
        """Move the water levels forward to time ``t`` in fixed steps (independent of the caller's step)."""
        while self.now + STEP <= t:
            self.now += STEP
            for s in range(3):
                rain = self.rain(self.now, s) if self.fronts else 0.0
                water, line = self.water[s], self.line[s]
                if rain == 0.0 and water == 0.0 and line == 0.0:
                    continue
                evaporation = STEP * (0.00030 + 0.000022 * max(0.0, self.track_temp - 10.0))
                water = min(1.0, max(0.0, water + STEP * 0.0055 * rain * (1.05 - water) - evaporation))
                # cars pump water off the line; rain refills it towards the off-line level
                line += STEP * 0.0060 * rain * (1.05 - line) - evaporation
                line -= STEP * 0.0007 * traffic * (1.0 - 0.75 * min(1.0, rain * 2.0))
                self.water[s] = water
                self.line[s] = min(water, max(0.0, line))

    # -- forecast -----------------------------------------------------------------------
    def forecast(self, precise: bool = False, horizon_min: int = 40, step_min: int = 5) -> list[ForecastPoint]:
        """A radar picture from the current time. Error grows with lead time; ``precise`` halves it."""
        bucket = int(self.now // 60)
        rng = random.Random(f"{self.forecast_seed}:{bucket}:{precise}")
        # a systematic timing error shared by the whole picture, plus independent local noise
        drift = rng.gauss(0.0, 0.5 if precise else 1.0)
        points = []
        for minutes in range(0, horizon_min + 1, step_min):
            error = minutes * (0.05 if precise else 0.12)
            t = self.now + 60.0 * max(0.0, minutes + drift * error)
            samples = [
                self.rain(t + dt * 60.0, s) for dt in (-1.5 * error, -error, 0.0, error, 1.5 * error) for s in range(3)
            ]
            wet_share = sum(x > 0.02 for x in samples) / len(samples)
            noise = rng.gauss(0.0, 0.004 * minutes * (0.5 if precise else 1.0))
            chance = min(0.99, max(0.01, wet_share + noise)) if minutes else (1.0 if self.raining() else 0.0)
            wet = [x for x in samples if x > 0.02]
            points.append(ForecastPoint(float(minutes), chance, sum(wet) / len(wet) if wet else 0.0))
        return points

    def expected_water(self, minutes: float, precise: bool = False) -> float:
        """Crude projection of line wetness ``minutes`` ahead, using only the forecast."""
        water = self.mean_water()
        points = self.forecast(precise)
        t = 0.0
        while t < minutes:
            point = points[min(len(points) - 1, int(t // 5))]
            rain = point.chance * point.intensity
            water = min(
                1.0, max(0.0, water + 60.0 * (0.0055 * rain * (1.05 - water)) - 60.0 * 0.0011 * (1 - min(1, rain * 2)))
            )
            t += 1.0
        return water


PRESETS = ("random", "dry", "light_rain", "storm", "drying", "changeable")


def make_weather(
    rng: random.Random,
    air_temp: float,
    track_temp: float,
    rain_chance: float,
    race_seconds: float,
    preset: str = "random",
    fronts: list[Front] | None = None,
) -> Weather:
    """Draw a weather timeline. ``fronts`` overrides everything (used by challenges)."""
    air = air_temp + rng.gauss(0.0, 2.2)
    track = track_temp + (air - air_temp) * 1.4 + rng.gauss(0.0, 1.5)
    forecast_seed = rng.getrandbits(32)

    def front(start: float, duration: float, peak: float) -> Front:
        gap = rng.uniform(15.0, 70.0)
        order = [0, 1, 2]
        rng.shuffle(order)
        lag = [0.0, 0.0, 0.0]
        for i, sector in enumerate(order):
            lag[sector] = i * gap
        return Front(start, duration, peak, (lag[0], lag[1], lag[2]))

    chosen: list[Front] = []
    start_wet = False
    if fronts is not None:
        chosen = list(fronts)
        start_wet = any(f.start < 0 for f in chosen)
    elif preset == "light_rain":
        chosen = [
            front(race_seconds * rng.uniform(0.15, 0.5), race_seconds * rng.uniform(0.25, 0.4), rng.uniform(0.3, 0.45))
        ]
    elif preset == "storm":
        chosen = [
            front(race_seconds * rng.uniform(0.1, 0.4), race_seconds * rng.uniform(0.35, 0.55), rng.uniform(0.75, 1.0))
        ]
    elif preset == "drying":
        chosen = [front(-900.0, 900.0 + race_seconds * rng.uniform(0.15, 0.3), rng.uniform(0.45, 0.65))]
        start_wet = True
    elif preset == "changeable":
        t = race_seconds * rng.uniform(0.05, 0.2)
        while t < race_seconds * 0.85:
            duration = race_seconds * rng.uniform(0.14, 0.24)
            chosen.append(front(t, duration, rng.uniform(0.3, 0.9)))
            t += duration + race_seconds * rng.uniform(0.2, 0.32)
    elif preset == "random" and rng.random() < rain_chance:
        for _ in range(1 if rng.random() < 0.7 else 2):
            chosen.append(
                front(
                    race_seconds * rng.uniform(-0.05, 0.8),
                    race_seconds * rng.uniform(0.12, 0.45),
                    rng.betavariate(2.0, 2.0),
                )
            )
        start_wet = any(f.start < 0 for f in chosen)
    weather = Weather(round(air, 1), round(track, 1), sorted(chosen, key=lambda f: f.start), forecast_seed)
    if start_wet:
        weather.now = min(f.start for f in weather.fronts)
        weather.now = math.floor(weather.now / STEP) * STEP
        weather.advance(0.0, traffic=0.3)
        weather.now = 0.0
    return weather
