import pytest
from hypothesis import given
from hypothesis import strategies as st

from pitwall.sim import fuel
from pitwall.sim.fuel import EngineMode, FuelMode
from pitwall.sim.tyres import (
    ALL,
    CLIFF,
    DRY,
    SPECS,
    Compound,
    TyreSet,
    ideal_compound,
    stint_losses,
    water_loss,
)


def drive(tyre: TyreSet, laps: float, load=1.0, track_temp=32.0, water=0.0, km=5.0, abrasion=1.0) -> TyreSet:
    for _ in range(int(laps * 10)):
        tyre.run(0.1, km / 10, load, abrasion, track_temp, water)
    return tyre


@pytest.mark.parametrize("compound", ALL)
def test_new_tyres_warm_up_into_their_window(compound):
    water = 0.0 if compound.is_dry else 0.35
    t = drive(TyreSet(compound), 4, water=water)
    assert SPECS[compound].lo <= t.temp <= SPECS[compound].hi


@pytest.mark.parametrize("compound", ALL)
def test_wear_grows_with_distance(compound):
    t = TyreSet(compound)
    seen = [drive(t, 1).wear for _ in range(5)]
    assert seen == sorted(seen) and seen[0] > 0


def test_softer_is_faster_but_wears_quicker():
    fresh = {c: TyreSet(c, temp=100).pace_loss() for c in DRY}
    assert fresh[Compound.SOFT] < fresh[Compound.MEDIUM] < fresh[Compound.HARD]
    worn = {c: drive(TyreSet(c), 10).wear for c in DRY}
    assert worn[Compound.SOFT] > worn[Compound.MEDIUM] > worn[Compound.HARD]


def test_softs_reach_temperature_before_hards():
    soft, hard = drive(TyreSet(Compound.SOFT), 0.5), drive(TyreSet(Compound.HARD), 0.5)
    assert SPECS[Compound.SOFT].lo - soft.temp < SPECS[Compound.HARD].lo - hard.temp


@pytest.mark.parametrize("compound", DRY)
def test_cliff_is_steeper_than_normal_wear(compound):
    at = lambda w: TyreSet(compound, wear=w, temp=100).pace_loss()
    assert at(CLIFF + 0.2) - at(CLIFF) > 3 * (at(CLIFF) - at(CLIFF - 0.2))
    assert TyreSet(compound, wear=0.9).past_cliff and not TyreSet(compound, wear=0.5).past_cliff


def test_cold_and_overheated_tyres_are_slow():
    good = TyreSet(Compound.MEDIUM, temp=100).pace_loss()
    assert TyreSet(Compound.MEDIUM, temp=60).pace_loss() > good + 1
    assert TyreSet(Compound.MEDIUM, temp=140).pace_loss() > good + 1


def test_pushing_costs_rubber():
    assert drive(TyreSet(Compound.SOFT), 8, load=1.15).wear > drive(TyreSet(Compound.SOFT), 8, load=1.0).wear * 1.15


def test_cold_running_grains_softs_most_and_grain_cleans_up():
    soft = drive(TyreSet(Compound.SOFT, temp=60), 2, track_temp=2)
    hard_spec = SPECS[Compound.HARD].grain
    assert soft.grain > 0 and hard_spec < SPECS[Compound.SOFT].grain
    before = soft.grain
    drive(soft, 4, track_temp=40)
    assert soft.grain < before


def test_treaded_tyres_shred_on_a_dry_track():
    assert drive(TyreSet(Compound.INTER), 5).wear > 2 * drive(TyreSet(Compound.INTER), 5, water=0.4).wear


@pytest.mark.parametrize(
    "water,expected", [(0.0, Compound.MEDIUM), (0.05, Compound.MEDIUM), (0.3, Compound.INTER), (0.9, Compound.WET)]
)
def test_ideal_compound(water, expected):
    assert ideal_compound(water) is expected


def test_right_tyre_has_no_water_loss_in_the_dry():
    assert water_loss(Compound.SOFT, 0.0) == 0.0
    assert water_loss(Compound.INTER, 0.0) > 3
    assert water_loss(Compound.WET, 0.0) > water_loss(Compound.INTER, 0.0)


@given(st.sampled_from(ALL), st.floats(0, 1))
def test_water_loss_never_negative(compound, water):
    assert water_loss(compound, water) >= 0


@given(
    st.sampled_from(ALL),
    st.lists(st.tuples(st.floats(0.4, 1.3), st.floats(0, 1)), min_size=1, max_size=40),
    st.floats(0, 55),
)
def test_tyre_state_stays_physical(compound, laps, track_temp):
    tyre = TyreSet(compound)
    wear = 0.0
    for load, water in laps:
        tyre.run(0.2, 1.0, load, 1.0, track_temp, water)
        assert tyre.wear >= wear
        wear = tyre.wear
        assert 0 <= tyre.grain <= 1
        assert -40 < tyre.temp < 200


def test_stint_losses_do_not_mutate_the_start_set():
    tyre = TyreSet(Compound.SOFT, wear=0.3)
    out = stint_losses(Compound.SOFT, 10, 5.0, 1.0, 30.0, start=tyre)
    assert len(out) == 10 and tyre.wear == 0.3
    assert out[-1] > stint_losses(Compound.SOFT, 10, 5.0, 1.0, 30.0)[-1]


# -- fuel ---------------------------------------------------------------------------------


@pytest.mark.parametrize("km,laps", [(4.0, 70), (5.5, 55), (6.2, 50)])
def test_start_fuel_just_covers_the_distance(km, laps):
    load = fuel.start_fuel(km, laps)
    assert laps < fuel.laps_of_fuel(load, km, EngineMode.STANDARD, FuelMode.NORMAL) < laps * 1.05
    assert fuel.laps_of_fuel(load, km, EngineMode.PUSH, FuelMode.RICH) < laps


@pytest.mark.parametrize("engine", list(EngineMode))
@pytest.mark.parametrize("mode", list(FuelMode))
def test_faster_modes_burn_more(engine, mode):
    burn = fuel.segment_burn(5.0, 1.0, engine, mode)
    ref = fuel.lap_burn(5.0)
    pace = fuel.ENGINE[engine].pace + fuel.FUEL[mode].pace
    if engine is EngineMode.STANDARD and mode is FuelMode.NORMAL:
        assert burn == pytest.approx(ref) and pace == 0
    if engine is EngineMode.PUSH and mode is FuelMode.RICH:
        assert burn > ref * 1.08 and pace < -0.3
    if mode is FuelMode.SAVE:
        assert burn < ref and pace > 0


def test_engine_modes_trade_pace_for_stress():
    e = fuel.ENGINE
    assert e[EngineMode.PUSH].pace < e[EngineMode.STANDARD].pace < e[EngineMode.CONSERVE].pace
    assert e[EngineMode.PUSH].stress > e[EngineMode.STANDARD].stress > e[EngineMode.CONSERVE].stress


def test_fuel_weight():
    assert fuel.weight_loss(100) == pytest.approx(3.0)
    assert fuel.weight_loss(-5) == 0


def test_slow_running_burns_less():
    assert fuel.segment_burn(5, 1, EngineMode.STANDARD, FuelMode.NORMAL, 0.5) == pytest.approx(fuel.lap_burn(5) / 2)
