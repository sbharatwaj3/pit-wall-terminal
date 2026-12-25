import pickle
from collections import Counter

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from pitwall.sim.engine import WARNINGS_PER_PENALTY, Race
from pitwall.sim.loader import load_grid
from pitwall.sim.models import (
    CommandKind,
    Decision,
    Entry,
    EventKind,
    Flag,
    FrontSpec,
    Instruction,
    RaceConfig,
    Status,
    fmt_time,
)
from pitwall.sim.overtake import contact_probability, pass_probability
from pitwall.sim.scoring import POINTS, points_for
from pitwall.sim.track import N_SEGS
from pitwall.sim.tyres import Compound

from .conftest import TRACK_IDS, make_config


def kinds(race: Race) -> Counter:
    return Counter(e.kind for e in race.events)


# -- whole races ---------------------------------------------------------------------------


@pytest.mark.parametrize("track_id", TRACK_IDS)
def test_every_track_produces_a_sane_race(track_id):
    race = Race(make_config(track_id, seed=4, laps=15)).run()
    rows = race.classification()
    assert race.finished and race.flag is Flag.CHEQUERED
    assert [r.position for r in rows] == list(range(1, 21))
    assert rows[0].laps == 15 and rows[0].time is not None
    finishers = [r for r in rows if r.time is not None]
    assert len(finishers) >= 10
    for car in race.cars:
        if car.status is Status.FINISHED:
            for lap in car.lap_times:
                assert lap > race.track.base_lap * 0.95


def test_full_distance_race(full_race):
    rows = full_race.classification()
    assert rows[0].laps == full_race.config.laps
    assert 0 <= (rows[1].time or 1e9) - rows[0].time < 90
    assert all(r.stops >= 1 for r in rows if r.laps == full_race.config.laps)
    assert full_race.passes > 10


def test_same_seed_same_race_different_seed_different_race():
    a, b = Race(make_config(seed=9)).run(), Race(make_config(seed=9)).run()
    assert a.fingerprint() == b.fingerprint()
    assert a.fingerprint() != Race(make_config(seed=10)).run().fingerprint()


@pytest.mark.parametrize("weather", ["dry", "storm", "changeable"])
def test_ticking_equals_running(weather):
    config = make_config(seed=21, laps=8, weather=weather)
    live = Race(config)
    while not live.finished:
        live.tick(7)
    assert live.fingerprint() == Race(config).run().fingerprint()


def test_tick_size_does_not_change_physics():
    a = Race(make_config(seed=5, laps=6, dt=0.25)).run()
    b = Race(make_config(seed=5, laps=6, dt=1.0)).run()
    assert [c.times for c in a.cars] == [c.times for c in b.cars]


def test_checkpoint_round_trip():
    race = Race(make_config(seed=6, laps=8))
    race.run_until(300)
    copy = pickle.loads(pickle.dumps(race))
    assert copy.run().fingerprint() == race.run().fingerprint()


def test_config_survives_json():
    config = make_config(seed=8, laps=5, fronts=[FrontSpec(start=60, duration=300, peak=0.7)])
    again = RaceConfig.model_validate_json(config.model_dump_json())
    assert Race(again).run().fingerprint() == Race(config).run().fingerprint()


def test_config_validation():
    with pytest.raises(ValidationError):
        make_config(controlled=[40])
    config = make_config()
    with pytest.raises(ValidationError):
        RaceConfig(track=config.track, entries=[config.entries[0]] * 2, seed=1, laps=10)


# -- properties ----------------------------------------------------------------------------

choices = st.one_of(
    st.tuples(st.just(CommandKind.PIT), st.sampled_from([c.value for c in Compound])),
    st.tuples(st.just(CommandKind.CANCEL_PIT), st.just("")),
    st.tuples(st.just(CommandKind.ENGINE), st.sampled_from(["push", "standard", "conserve"])),
    st.tuples(st.just(CommandKind.FUEL), st.sampled_from(["rich", "normal", "save"])),
    st.tuples(st.just(CommandKind.INSTRUCT), st.sampled_from([i.value for i in Instruction])),
    st.tuples(st.just(CommandKind.FORECAST), st.just("")),
    st.tuples(st.just(CommandKind.AUTO), st.sampled_from(["on", "off"])),
)
decision_lists = st.lists(st.tuples(st.integers(0, 3000), st.sampled_from([4, 5]), choices), max_size=12)
weathers = st.sampled_from(["dry", "storm", "changeable", "drying"])


@settings(max_examples=20)
@given(st.integers(0, 10**6), decision_lists, weathers)
def test_live_race_equals_replay_and_invariants_hold(seed, plan, weather):
    config = make_config(seed=seed, laps=7, controlled=[4, 5], weather=weather, incidents=3.0)
    live = Race(config)
    todo = sorted(plan, key=lambda p: p[0])
    counts = [0] * 20
    while not live.finished:
        while todo and todo[0][0] <= live.ticks:
            _, car, (kind, value) = todo.pop(0)
            live.command(car, kind, value)
        live.tick(40)
        order = live.ranking()
        assert sorted(order) == list(range(20))
        gaps = live.gaps()
        assert [g[0] for g in gaps] == order
        assert all(gap >= 0 and interval >= 0 for _, gap, interval in gaps)
        for c in live.cars:
            assert c.lap * N_SEGS <= c.count <= (c.lap + 1) * N_SEGS
            assert c.count >= counts[c.index]
            counts[c.index] = c.count
            assert c.times == sorted(c.times)
            assert 0 <= c.battery <= 1
            assert 0 <= live.progress(c) < 1
    replay = Race(config, live.decisions).run()
    assert replay.fingerprint() == live.fingerprint()
    assert replay.decisions == live.decisions


@settings(max_examples=15)
@given(st.integers(0, 10**6))
def test_results_are_consistent(seed):
    race = Race(make_config("cinder_canyon", seed=seed, laps=6, incidents=4.0)).run()
    rows = race.classification()
    assert sorted(r.car for r in rows) == list(range(20))
    laps = [r.laps for r in rows if r.time is not None]
    assert laps == sorted(laps, reverse=True)
    same_lap = [r.time for r in rows if r.time is not None and r.laps == 6]
    assert same_lap == sorted(same_lap)
    assert sum(r.points for r in rows) <= sum(POINTS) + 1


# -- commands ------------------------------------------------------------------------------


def test_player_pit_call():
    race = Race(make_config(seed=2, controlled=[3], incidents=0))
    race.run_until(100)
    old = race.cars[3].tyre.compound
    assert race.command(3, CommandKind.PIT, "hard")
    race.run_until(400)
    car = race.cars[3]
    assert [(s.old, s.new) for s in car.stops] == [(old, Compound.HARD)]
    assert car.tyre.compound is Compound.HARD and car.pit_request is None


def test_a_stop_costs_roughly_the_pit_loss():
    base = make_config(seed=2, laps=10, controlled=[0], incidents=0)
    base = base.model_copy(update={"entries": base.entries[:2]})
    stay, stop = Race(base), Race(base, [Decision(400, 0, CommandKind.PIT, "medium")])
    a, b = stay.run().cars[0], stop.run().cars[0]
    lost = sum(b.lap_times[:4]) - sum(a.lap_times[:4])
    assert abs(lost - race_pit_loss(stay)) < 6


def race_pit_loss(race: Race) -> float:
    return race.track.spec.pit_loss_s


def test_cancel_and_refusals():
    race = Race(make_config(controlled=[3]))
    race.run_until(20)
    assert not race.command(3, CommandKind.CANCEL_PIT)
    assert race.command(3, CommandKind.PIT, "soft")
    assert race.command(3, CommandKind.CANCEL_PIT)
    assert not race.command(7, CommandKind.PIT, "soft"), "rivals do not take our calls"
    assert race.command(3, CommandKind.FORECAST)
    assert not race.command(3, CommandKind.FORECAST), "forecast has a cooldown"
    assert len(race.decisions) == 3
    race.run()
    assert not race.command(3, CommandKind.ENGINE, "push")


def test_modes_change_pace_and_fuel():
    def run(*decisions):
        config = make_config(seed=3, laps=8, controlled=[0], incidents=0)
        config = config.model_copy(update={"entries": config.entries[:2]})
        return Race(config, [Decision(0, 0, k, v) for k, v in decisions]).run().cars[0]

    normal = run()
    push = run((CommandKind.ENGINE, "push"), (CommandKind.INSTRUCT, "push"), (CommandKind.FUEL, "rich"))
    save = run((CommandKind.ENGINE, "conserve"), (CommandKind.FUEL, "save"))
    assert sum(push.lap_times) < sum(normal.lap_times) - 1 < sum(save.lap_times)
    assert push.fuel < normal.fuel < save.fuel
    assert push.tyre.wear > normal.tyre.wear


def test_auto_strategist_takes_over():
    config = make_config("samaar", seed=5, laps=40, controlled=[2], incidents=0)
    idle = Race(config).run()
    helped = Race(config, [Decision(4, 2, CommandKind.AUTO, "on")]).run()
    assert not idle.cars[2].stops
    assert helped.cars[2].stops


def test_let_by_swaps_team_mates():
    grid = load_grid()
    team = grid.teams[0]
    slow, fast = (d for d in grid.team_drivers(team.id))
    entries = [
        Entry.build(slow, team, pace=60, compound=Compound.HARD, gap=0.0),
        Entry.build(fast, team, pace=95, compound=Compound.SOFT, gap=0.6),
    ]
    config = make_config("port_caldera", laps=5, controlled=[0], incidents=0)
    config = config.model_copy(update={"entries": entries})
    race = Race(config, [Decision(0, 0, CommandKind.INSTRUCT, "let_by")])
    race.run_until(60)
    assert race.ranking()[0] == 1


# -- race control ----------------------------------------------------------------------------


def find_race(kind: EventKind, **kw) -> Race:
    for seed in range(60):
        race = Race(make_config(seed=seed, laps=14, incidents=4.0, **kw)).run()
        if kinds(race)[kind]:
            return race
    raise AssertionError(f"no {kind} in 60 races")


def test_safety_car_bunches_the_field_and_bans_passing():
    for seed in range(40):
        race = Race(make_config(seed=seed, laps=14, incidents=3.0))
        while not race.finished and race.flag is not Flag.SC:
            race.tick(20)
        if race.finished:
            continue
        order = [i for i in race.ranking() if race.cars[i].status is Status.RUNNING]
        start = race.time
        before = race.gaps()
        while race.flag is Flag.SC and not race.finished:
            race.tick(4)
        after = race.gaps()
        passes = [e for e in race.events_between(start + 8, race.time) if e.kind is EventKind.OVERTAKE]
        lapped = [e for e in passes if race.cars[e.car].lap > race.cars[e.other].lap]
        assert len(passes) - len(lapped) <= 1
        if race.time - start > 200:
            spread = lambda g: sum(x[2] for x in g[:12])
            assert spread(after) < max(20.0, spread(before) * 0.8)
            assert order
            return
    raise AssertionError("no long safety car found")


def test_vsc_appears_and_ends():
    race = find_race(EventKind.VSC)
    vsc = next(e for e in race.events if e.kind is EventKind.VSC)
    assert any(e.kind in (EventKind.GREEN, EventKind.RED_FLAG, EventKind.SAFETY_CAR, EventKind.CHEQUERED)
               and e.time > vsc.time for e in race.events)  # fmt: skip


def test_red_flag_parks_everyone_then_restarts_on_fresh_tyres():
    race = find_race(EventKind.RED_FLAG)
    red = next(e for e in race.events if e.kind is EventKind.RED_FLAG)
    restart = next(e for e in race.events if e.kind is EventKind.RESTART)
    assert restart.time > red.time + 30
    free = [s for c in race.cars for s in c.stops if s.stationary == 0.0]
    assert len(free) >= 10
    assert race.finished


@pytest.mark.parametrize("when", [200.0, 260.0, 281.0, 288.0, 300.0, 330.0])
def test_nobody_gains_or_loses_a_lap_under_a_red_flag(when):
    race = Race(make_config(seed=3, laps=14, incidents=0))
    race.run_until(when)
    lead = race.cars[race.ranking()[0]].count
    down = {c.index: (lead - c.count) // N_SEGS for c in race.cars}
    order = race.ranking()
    race._red_flag(race.time)
    while not any(e.kind is EventKind.RESTART for e in race.events):
        race.run_until(race.time + 5)
    held = race.cars[order[0]].lap
    assert {i: held - race.cars[i].lap for i in order} == down


def test_retired_cars_stay_retired():
    race = find_race(EventKind.CRASH)
    crash = next(e for e in race.events if e.kind is EventKind.CRASH)
    car = race.cars[crash.car]
    assert car.status is Status.OUT and car.finish_time is None
    assert max(car.times, default=0) <= crash.time
    row = next(r for r in race.classification() if r.car == car.index)
    assert row.time is None and row.points == 0 and row.status == "accident"


def test_no_incidents_setting():
    race = Race(make_config(seed=1, laps=20, incidents=0)).run()
    assert all(c.status is Status.FINISHED for c in race.cars)
    assert not any(c.penalty_total for c in race.cars)


# -- penalties -------------------------------------------------------------------------------


def test_track_limits_warnings_become_a_penalty():
    race = Race(make_config("ardenfall", seed=2, laps=30, incidents=5.0)).run()
    k = kinds(race)
    limits = [e for e in race.events if e.kind is EventKind.PENALTY and e.text == "track limits"]
    assert limits
    assert k[EventKind.WARNING] >= WARNINGS_PER_PENALTY * len(limits)
    assert all(e.value == 5.0 for e in limits)


def test_unserved_penalty_is_added_to_race_time():
    race = Race(make_config(seed=3, laps=6, incidents=0, controlled=[0]))
    race.run_until(200)
    race._penalise(race.cars[0], race.time, 5.0, "test")
    race.run()
    car = race.cars[0]
    assert car.finish_time == pytest.approx(car.times[-1] + 5.0)


def test_penalty_served_in_the_pits_is_not_added_again():
    race = Race(make_config(seed=3, laps=9, incidents=0, controlled=[0]))
    race.run_until(150)
    race._penalise(race.cars[0], race.time, 5.0, "test")
    race.command(0, CommandKind.PIT, "medium")
    race.run()
    car = race.cars[0]
    assert car.finish_time == pytest.approx(car.times[-1])
    assert car.stops[0].stationary > 6.5
    assert kinds(race)[EventKind.PENALTY_SERVED] == 1


def test_one_compound_rule():
    race = Race(make_config("samaar", seed=5, laps=12, incidents=0, controlled=[0])).run()
    assert race.cars[0].penalty_total == 30.0
    wet = Race(make_config(seed=5, laps=12, incidents=0, controlled=[0], weather="drying")).run()
    assert wet.cars[0].penalty_total == 0.0


def test_short_races_waive_the_compound_rule_and_the_ai_knows():
    short = Race(make_config("loch_verrin", seed=5, laps=8, incidents=0)).run()
    assert sum(len(c.stops) for c in short.cars) == 0
    assert all(c.penalty_total == 0 for c in short.cars)
    long = Race(make_config("loch_verrin", seed=5, laps=12, incidents=0)).run()
    assert all(len(c.used) >= 2 for c in long.cars)


def test_running_dry_ends_the_race():
    config = make_config(seed=1, laps=10, incidents=0)
    entries = [e.model_copy(update={"fuel_factor": 0.4}) if i == 0 else e for i, e in enumerate(config.entries)]
    race = Race(config.model_copy(update={"entries": entries, "controlled": [0]})).run()
    assert race.cars[0].status is Status.OUT and race.cars[0].out_reason == "out of fuel"


def test_double_stack_makes_the_second_car_wait():
    config = make_config(seed=4, laps=10, incidents=0)
    pair = [i for i, e in enumerate(config.entries) if e.team_id == "corvane"]
    race = Race(config.model_copy(update={"controlled": pair}))
    race.run_until(100)
    for i in pair:
        race.command(i, CommandKind.PIT, "hard")
    race.run_until(400)
    stops = sorted((race.cars[i].stops[0] for i in pair), key=lambda s: s.time)
    if stops[1].time < stops[0].time + stops[0].stationary:
        assert stops[1].stationary > stops[0].stationary


# -- overtaking and scoring ----------------------------------------------------------------


def duel(**changes):
    race = Race(make_config(seed=1, laps=5))
    a, b = race.cars[0], race.cars[1]
    a.loss, b.loss = 2.0, 2.0
    for name, value in changes.items():
        side, attr = name.split("_", 1)
        setattr(a if side == "att" else b, attr, value)
    return a, b, race.track


def best_zone(track):
    return max(track.segments, key=lambda s: s.passing)


def test_pace_advantage_helps_overtaking():
    seg = best_zone(duel()[2])
    values = [pass_probability(*duel(def_loss=2.0 + d)[:2], seg) for d in (0, 0.5, 1, 2, 4)]
    assert values == sorted(values) and values[-1] > 3 * values[0]


def test_zones_defence_battery_and_tyres_matter():
    a, b, track = duel(def_loss=3.0)
    seg, worst = best_zone(track), min(track.segments, key=lambda s: s.passing)
    base = pass_probability(a, b, seg)
    assert base > pass_probability(a, b, worst)
    b.instruction = Instruction.DEFEND
    assert pass_probability(a, b, seg) < base
    b.instruction = Instruction.NEUTRAL
    b.battery = 0.0
    assert pass_probability(a, b, seg) > base
    b.battery = 0.8
    b.tyre.wear = 0.6
    assert pass_probability(a, b, seg) > base


@given(st.floats(-10, 10), st.floats(0, 1), st.booleans())
def test_probabilities_are_probabilities(delta, battery, opening):
    a, b, track = duel(def_loss=2.0 + delta, att_battery=battery)
    for seg in track.segments[::5]:
        assert 0 <= pass_probability(a, b, seg, opening) <= 1
        assert 0 <= contact_probability(a, b, opening) <= 0.05


@pytest.mark.parametrize("position,expected", [(1, 20), (2, 16), (10, 1), (11, 0), (20, 0)])
def test_points(position, expected):
    assert points_for(position) == expected


def test_fastest_lap_point_needs_points_finish():
    assert points_for(5, fastest_lap=True) == points_for(5) + 1
    assert points_for(15, fastest_lap=True) == 0
    assert points_for(1, classified=False) == 0


@pytest.mark.parametrize(
    "value,text", [(None, "--:--.---"), (83.4567, "1:23.457"), (3725.5, "1:02:05.500"), (9.0, "0:09.000")]
)
def test_fmt_time(value, text):
    assert fmt_time(value) == text
