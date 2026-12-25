import statistics

import pytest

from pitwall.sim.loader import load_grid, load_track
from pitwall.sim.models import default_entries
from pitwall.sim.sessions import (
    MAX_SETUP_GAIN,
    Programme,
    QualiCall,
    Qualifying,
    Release,
    Risk,
    run_practice,
    true_life,
)
from pitwall.sim.tyres import DRY, Compound


@pytest.fixture
def entries():
    return default_entries(load_grid())


def quali(entries, seed=1, weather="dry", track="samaar"):
    return Qualifying(load_track(track), entries, seed, weather)


def test_long_runs_build_knowledge(entries):
    track = load_track("samaar")
    d = entries[0].driver_id
    one = run_practice(track, {d: [Programme.LONG_SOFT]}, entries, 1)
    three = run_practice(track, {d: [Programme.LONG_SOFT] * 3}, entries, 1)
    assert 0 < one.knowledge[Compound.SOFT] < three.knowledge[Compound.SOFT] < 1
    assert one.knowledge[Compound.HARD] == 0
    assert three.measured_life[Compound.SOFT] == pytest.approx(true_life(track.spec, Compound.SOFT), rel=0.25)


def test_setup_work_has_diminishing_returns(entries):
    d = entries[0].driver_id
    gains = [
        run_practice(load_track("samaar"), {d: [Programme.SETUP] * n}, entries, 3).setup_gain[d] for n in (1, 2, 3)
    ]
    assert 0 < gains[0] < gains[1] < gains[2] < MAX_SETUP_GAIN
    assert gains[2] - gains[1] < gains[0]


def test_only_three_runs_count(entries):
    d = entries[0].driver_id
    result = run_practice(load_track("samaar"), {d: [Programme.SETUP] * 9}, entries, 3)
    assert len(result.log) == 3


def test_more_knowledge_means_less_prediction_error(entries):
    d = entries[0].driver_id
    nothing = run_practice(load_track("samaar"), {}, entries, 1)
    lots = run_practice(load_track("samaar"), {d: [Programme.LONG_MEDIUM] * 3}, entries, 1)
    spread = lambda r: statistics.mean(abs(r.tyre_bias(s)[Compound.MEDIUM]) for s in range(200))
    assert spread(lots) < 0.4 * spread(nothing)


def test_knockout_format(entries):
    q = quali(entries)
    sizes = []
    while not q.finished:
        sizes.append(len(q.run_round()))
    assert sizes == [20, 15, 10]
    assert sorted(q.grid) == list(range(20))
    pole = q.results[2][0]
    assert q.grid[0] == pole.entry
    assert q.grid[19] == q.results[0][-1].entry
    with pytest.raises(RuntimeError):
        q.run_round()


def test_qualifying_is_repeatable(entries):
    assert quali(entries, 5).run_all() == quali(entries, 5).run_all()
    assert quali(entries, 5).run_all() != quali(entries, 6).run_all()


def test_sharp_rivals_go_early_when_rain_is_coming(entries):
    from pitwall.sim.weather import Front

    def early(difficulty):
        q = quali(entries, 4)
        q.difficulty = difficulty
        q.weather.fronts = [Front(400, 2000, 0.6, (0.0, 0.0, 0.0))]
        return sum(q._ai_call().release is Release.EARLY for _ in range(200))

    assert early(1.0) == 200 > early(0.2) + 50


def test_fast_cars_qualify_well_on_average(entries):
    grids = [quali(entries, s).run_all() for s in range(40)]
    average = [statistics.mean(g.index(i) for g in grids) for i in range(20)]
    assert statistics.mean(average[:4]) < 6 < 13 < statistics.mean(average[-4:])


def test_risk_and_release_trade_offs(entries):
    q = quali(entries)
    laps = lambda **kw: [q.lap_time(0, QualiCall(**kw), 0.0).time for _ in range(400)]
    clean = lambda values: statistics.mean(v for v in values if v is not None)
    assert clean(laps(risk=Risk.ALL_IN)) < clean(laps(risk=Risk.NORMAL)) < clean(laps(risk=Risk.BANKER))
    assert any(v is None for v in laps(risk=Risk.ALL_IN))
    assert all(v is not None for v in laps(risk=Risk.BANKER))
    assert clean(laps(release=Release.LATE)) < clean(laps(release=Release.EARLY))


def test_wet_qualifying_uses_wet_tyres_and_is_slower(entries):
    dry, wet = quali(entries, 3), quali(entries, 3, "storm")
    dry.run_all()
    wet.run_all()
    assert wet.outlook() and dry.outlook()
    slowest = max(r[0].time for r in wet.results)
    assert slowest > max(r[0].time for r in dry.results) + 2
    assert any(lap.compound not in DRY for r in wet.results for lap in r)
