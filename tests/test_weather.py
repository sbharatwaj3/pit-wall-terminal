import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pitwall.sim.weather import PRESETS, Front, Weather, make_weather

FRONT = Front(600, 1200, 0.8, (0.0, 30.0, 60.0))


def weather(*fronts: Front, seed=5) -> Weather:
    return Weather(20, 30, list(fronts), seed)


def test_rain_arrives_sector_by_sector():
    w = weather(FRONT)
    assert w.rain(625, 0) > 0 and w.rain(625, 1) == 0 and w.rain(625, 2) == 0
    assert w.rain(680, 2) > 0
    assert w.rain(599, 0) == 0 and w.rain(1900, 0) == 0


def test_track_gets_wet_then_a_dry_line_appears():
    w = weather(FRONT)
    w.advance(1500)
    assert w.mean_water() > 0.3 and w.is_wet
    peak = w.mean_water()
    w.advance(2000)
    assert w.mean_water() < peak
    assert all(line < off for line, off in zip(w.line, w.water, strict=True)), "racing line dries first"
    w.advance(5000)
    assert w.mean_water() == 0 and not w.is_wet


def test_wet_track_is_cooler():
    w = weather(FRONT)
    before = w.current_track_temp()
    w.advance(1500)
    assert w.current_track_temp() < before


def test_advance_does_not_depend_on_step_size():
    a, b = weather(FRONT), weather(FRONT)
    a.advance(1777)
    for t in range(0, 1778, 1):
        b.advance(t)
    assert a.line == b.line and a.water == b.water


def test_forecast_is_repeatable_and_bounded():
    w = weather(FRONT)
    first = w.forecast()
    assert first == w.forecast()
    assert all(0 <= p.chance <= 1 and 0 <= p.intensity <= 1 for p in first)
    assert first[0].chance == 0.0 and first[3].chance > 0.5


def test_forecast_uncertainty_shrinks_with_precision_and_lead_time():
    def error(precise: bool, lead: int) -> float:
        total = 0.0
        for seed in range(150):
            w = weather(Front(lead * 60 - 90, 1200, 0.8, (0.0, 0.0, 0.0)), seed=seed)
            p = w.forecast(precise)[lead // 5]
            total += 1.0 - p.chance  # it really will be raining at that moment
        return total / 150

    assert error(True, 30) < error(False, 30)
    assert error(False, 5) < error(False, 30)


@pytest.mark.parametrize("preset", PRESETS)
def test_presets(preset):
    results = [make_weather(random.Random(s), 20, 30, 0.5, 5400, preset) for s in range(30)]
    if preset == "dry":
        assert all(not w.fronts for w in results)
    elif preset == "random":
        assert 0 < sum(bool(w.fronts) for w in results) < 30
    else:
        assert all(w.fronts for w in results)
    if preset == "drying":
        assert all(w.mean_water() > 0.15 and w.now == 0 for w in results)


def test_rain_chance_is_respected():
    hits = sum(bool(make_weather(random.Random(s), 20, 30, 0.3, 5400).fronts) for s in range(400))
    assert 80 < hits < 160


@given(st.floats(0, 3000), st.floats(60, 3000), st.floats(0, 1), st.floats(0, 9000))
def test_water_always_in_range(start, duration, peak, until):
    w = weather(Front(start, duration, peak, (0.0, 10.0, 90.0)))
    w.advance(until)
    for line, off in zip(w.line, w.water, strict=True):
        assert 0 <= line <= off <= 1
