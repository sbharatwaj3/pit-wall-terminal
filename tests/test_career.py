import contextlib
import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pitwall.career import season as rules
from pitwall.career.development import BRANCHES, TREE, available
from pitwall.career.models import SCHEMA_VERSION, Career, PartState, ResultLine, RoundResult
from pitwall.career.save import (
    MIGRATIONS,
    SaveError,
    career_dir,
    free_name,
    list_saves,
    load_career,
    migrate,
    save_career,
    save_path,
)
from pitwall.sim.sessions import Programme
from pitwall.sim.tyres import Compound


@pytest.fixture
def career() -> Career:
    return rules.new_career("Test", "kestrel", 7)


@pytest.fixture(scope="module")
def finished_season() -> str:
    """A career at the end of season one, as JSON so every test gets a fresh copy."""
    c = rules.new_career("Done", "brightwater", 3)
    while not c.season_over:
        rules.simulate_round(c, 0.12)
    return c.model_dump_json()


@pytest.fixture
def ended(finished_season) -> Career:
    return Career.model_validate_json(finished_season)


# -- set-up -----------------------------------------------------------------------------------


def test_new_career(career):
    assert len(career.calendar) == 12 and len(set(career.calendar)) == 12
    assert len(career.teams) == 10
    assert all(len(career.team_drivers(t.id)) == 2 for t in career.teams)
    assert career.player.sponsor is not None and career.player.cash > 0


def test_same_seed_same_career():
    assert rules.new_career("a", "veloq", 5) == rules.new_career("a", "veloq", 5)


def test_salaries_follow_ability(career):
    ranked = sorted(career.drivers, key=lambda d: d.rating)
    assert rules.salary_for(ranked[-1]) > 3 * rules.salary_for(ranked[0])


def test_sponsor_risk_ladder(career):
    safe, balanced, bold = rules.sponsor_offers(career)
    assert safe.base > balanced.base > bold.base
    assert safe.bonus < balanced.bonus < bold.bonus
    assert safe.target > balanced.target > bold.target


# -- development -------------------------------------------------------------------------------


def test_tree_is_well_formed():
    assert {u.branch for u in TREE.values()} == set(BRANCHES)
    for u in TREE.values():
        assert all(n in TREE for n in u.needs) and u.cost > 0 and u.races >= 1 and u.effect()
    done: list[str] = []
    while options := available(done, []):
        done += [u.id for u in options]
    assert set(done) == set(TREE), "every upgrade must be reachable"


def test_upgrade_lifecycle(career):
    team = career.player
    cash, aero = team.cash, team.aero
    rules.start_upgrade(career, "aero_floor")
    assert team.cash == pytest.approx(cash - 4.0) and team.spent == 4.0
    with pytest.raises(rules.CareerError, match="Already"):
        rules.start_upgrade(career, "aero_floor")
    assert team.aero == aero
    rules._advance_projects(career)
    assert team.aero == pytest.approx(aero + 1.2) and team.upgrades == ["aero_floor"]


def test_upgrade_refusals(career):
    with pytest.raises(rules.CareerError, match="Needs first: Sculpted floor"):
        rules.start_upgrade(career, "aero_wing")
    career.player.cash = 1.0
    with pytest.raises(rules.CareerError, match="cash"):
        rules.start_upgrade(career, "aero_floor")
    career.player.cash = 500.0
    career.player.spent = career.rules.budget_cap - 1
    with pytest.raises(rules.CareerError, match="budget cap"):
        rules.start_upgrade(career, "aero_floor")
    career.player.spent = 0
    rules.start_upgrade(career, "aero_floor")
    rules.start_upgrade(career, "power_map")
    with pytest.raises(rules.CareerError, match="projects at once"):
        rules.start_upgrade(career, "ops_drills")


# -- parts -------------------------------------------------------------------------------------


def test_old_parts_hurt_reliability(career):
    fresh = {e.driver_id: e.reliability for e in rules.build_entries(career)}
    driver = career.team_drivers("kestrel")[0]
    career.player.parts[0].engine = PartState(used=1, age=6)
    after = {e.driver_id: e.reliability for e in rules.build_entries(career)}
    assert after[driver.id] < fresh[driver.id] - 10
    assert [rules.part_penalty(a) for a in range(8)] == sorted(rules.part_penalty(a) for a in range(8))


def test_exceeding_the_allocation_costs_grid_places(career):
    first, second = career.team_drivers("kestrel")
    assert rules.fit_part(career, first.id, "engine") == 0
    with pytest.raises(rules.CareerError, match="Already changed"):
        rules.fit_part(career, first.id, "engine")
    career.player.parts[1].gearbox.used = career.rules.allocation
    assert rules.fit_part(career, second.id, "gearbox") == rules.PART_GRID_PENALTY
    assert rules.grid_penalties(career) == {second.id: 5}
    others = [d.id for d in career.drivers if d.team and d.team != "kestrel"]
    career.weekend.grid = [second.id, first.id, *others]
    grid = rules.starting_grid(career)
    assert grid.index(second.id) == 5 and grid[0] == first.id and sorted(grid) == sorted(career.weekend.grid)


def test_no_parts_after_qualifying(career):
    career.weekend.stage = "race"
    with pytest.raises(rules.CareerError, match="sealed"):
        rules.fit_part(career, career.team_drivers("kestrel")[0].id, "engine")


# -- weekend -----------------------------------------------------------------------------------


def test_whole_weekend(career):
    ids = [d.id for d in career.team_drivers(career.team)]
    rules.practice(career, {i: [Programme.LONG_SOFT, Programme.SETUP] for i in ids})
    assert career.weekend.stage == "qualifying" and career.weekend.knowledge["soft"] > 0.5
    session = rules.make_qualifying(career)
    session.run_all()
    rules.finish_qualifying(career, session)
    config = rules.race_config(career, 0.15, {ids[0]: Compound.HARD})
    assert [e.driver_id for e in config.entries] == career.weekend.grid
    assert {config.entries[i].driver_id for i in config.controlled} == set(ids)
    assert next(e for e in config.entries if e.driver_id == ids[0]).compound is Compound.HARD
    cash = career.player.cash
    from pitwall.sim.engine import Race

    ledger = rules.apply_race(career, Race(config).run())
    assert career.player.cash == pytest.approx(cash + sum(ledger.values()), abs=0.03)
    assert career.round == 1 and career.weekend.stage == "practice"
    assert len(career.results) == 1 and len(career.results[0].lines) == 20
    assert career.player.parts[0].engine.age == 1


def test_resuming_a_saved_weekend_gives_the_same_race(career):
    ids = [d.id for d in career.team_drivers(career.team)]
    rules.practice(career, {ids[0]: [Programme.SETUP]})
    copy = Career.model_validate_json(career.model_dump_json())
    for c in (career, copy):
        session = rules.make_qualifying(c)
        session.run_all()
        rules.finish_qualifying(c, session)
    assert rules.race_config(career) == rules.race_config(copy)


def test_morale_reacts_to_results(career):
    ids = [d.id for d in career.drivers if d.team]
    hero, victim = career.team_drivers("pemberly")[0], career.team_drivers("corvane")[0]
    order = [hero.id, *[i for i in ids if i not in (hero.id, victim.id)], victim.id]
    lines = [
        ResultLine(driver=i, team=career.driver(i).team, position=n, grid=n, points=0) for n, i in enumerate(order, 1)
    ]
    before = hero.morale, victim.morale
    rules._update_morale(career, RoundResult(track="samaar", lines=lines))
    assert hero.morale > before[0] and victim.morale < before[1]


def test_happy_drivers_are_faster(career):
    d = career.team_drivers("kestrel")[0]
    pace = {}
    for mood in (20.0, 95.0):
        d.morale = mood
        pace[mood] = next(e.pace for e in rules.build_entries(career) if e.driver_id == d.id)
    assert pace[95.0] > pace[20.0] + 1


# -- standings ---------------------------------------------------------------------------------


def _round(career, finishing: list[tuple[str, float]]) -> RoundResult:
    return RoundResult(
        track="samaar",
        lines=[
            ResultLine(driver=d, team=career.driver(d).team, position=n, grid=n, points=p)
            for n, (d, p) in enumerate(finishing, 1)
        ],
    )


def test_standings_and_countback(career):
    a, b, c = "idris", "rafe", "anton"
    career.results = [_round(career, [(a, 10), (b, 8), (c, 4)]), _round(career, [(b, 5), (c, 4), (a, 3)])]
    table = rules.driver_standings(career)
    # equal on 13 points with one win each: b's second place beats a's third
    assert [s.id for s in table[:3]] == [b, a, c]
    assert table[0].wins == 1 and table[0].podiums == 2
    teams = rules.team_standings(career)
    assert sum(t.points for t in teams) == sum(s.points for s in table) == 34


def test_points_add_up_over_a_season(ended):
    from pitwall.sim.scoring import POINTS

    total = sum(s.points for s in rules.driver_standings(ended))
    assert 12 * sum(POINTS) <= total <= 12 * (sum(POINTS) + 1)
    assert total == sum(s.points for s in rules.team_standings(ended))


# -- winter ------------------------------------------------------------------------------------


def test_season_cannot_close_early(career):
    with pytest.raises(rules.CareerError):
        rules.close_season(career)
    with pytest.raises(rules.CareerError):
        rules.start_next_season(career)
    with pytest.raises(rules.CareerError):
        rules.sign_driver(career, "tova", 2.0, 1)


def test_close_season_crowns_champions(ended):
    champion = rules.driver_standings(ended)[0].id
    summary = rules.close_season(ended)
    assert summary.season == 1 and 1 <= summary.player_team_position <= 10
    assert next(d for d in ended.drivers if d.id == champion).titles == 1
    assert ended.offers_open and len(ended.history) == 1
    with pytest.raises(rules.CareerError):
        rules.close_season(ended)
    with pytest.raises(rules.CareerError):
        rules.apply_race(ended, None)


def test_market(ended):
    rules.close_season(ended)
    for d in ended.team_drivers(ended.team):
        rules.release_driver(ended, d.id)
    free = [d for d in ended.drivers if not d.team]
    assert len(free) >= 8
    target = min(free, key=lambda d: d.rating)
    assert rules.signing_chance(ended, target, 9.0) == 1.0
    assert rules.sign_driver(ended, target.id, 9.0, 2)
    assert target.team == ended.team and target.contract == 2
    with pytest.raises(rules.CareerError, match="under contract"):
        rules.sign_driver(ended, target.id, 9.0, 2)


def test_a_refusal_is_final(ended):
    rules.close_season(ended)
    for d in ended.team_drivers(ended.team):
        rules.release_driver(ended, d.id)
    star = max((d for d in ended.drivers if not d.team), key=lambda d: d.rating)
    assert not rules.sign_driver(ended, star.id, 0.5, 1)
    with pytest.raises(rules.CareerError, match="already turned you down"):
        rules.sign_driver(ended, star.id, 50.0, 1)


def test_better_offers_are_more_convincing(ended):
    d = ended.drivers[0]
    chances = [rules.signing_chance(ended, d, rules.salary_for(d) * k) for k in (0.5, 1.0, 1.5)]
    assert chances == sorted(chances) and chances[0] < chances[2]


def test_next_season(ended):
    rules.close_season(ended)
    rules.start_next_season(ended)
    assert ended.season == 2 and ended.round == 0 and not ended.results
    assert all(len(ended.team_drivers(t.id)) == 2 for t in ended.teams)
    assert ended.player.upgrades == [] and ended.player.spent == 0
    for attr in ("id", "code", "number"):
        values = [getattr(d, attr) for d in ended.drivers]
        assert len(set(values)) == len(values)


def test_five_seasons_in_a_row():
    c = rules.new_career("Long", "tarnlocke", 11)
    for expected in range(1, 6):
        assert c.season == expected
        rules.simulate_season(c, 0.12)
        assert all(55 <= getattr(t, a) <= 99 for t in c.teams for a in ("power", "aero"))
        assert all(35 <= d.pace <= 99 and 5 <= d.morale <= 100 for d in c.drivers)
        assert c.player.cash > 0
    assert len(c.history) == 5


# -- saving ------------------------------------------------------------------------------------


def test_save_round_trip(career, ended):
    for c in (career, ended):
        assert load_career(save_career(c)) == c


def test_new_careers_never_overwrite(career):
    save_career(career)
    assert free_name("Test") == "Test 2"
    assert free_name("Other") == "Other"
    assert save_path("../../etc/passwd").parent == career_dir()


def old_save(career: Career, version: int) -> dict:
    """Rebuild what an older release would have written."""
    data = json.loads(career.model_dump_json())
    if version <= 2:
        data["budget_cap"] = data.pop("rules")["budget_cap"]
        del data["weekend"], data["offers_open"]
        for team in data["teams"]:
            projects = team.pop("projects")
            team["project"] = projects[0] if projects else None
    if version == 1:
        for team in data["teams"]:
            team["money"] = team.pop("cash")
            del team["parts"]
        for d in data["drivers"]:
            del d["morale"]
    data["version"] = version
    return data


@pytest.mark.parametrize("version", [1, 2])
def test_old_saves_are_migrated(career, version):
    rules.start_upgrade(career, "aero_floor")
    path = career_dir() / "old.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(old_save(career, version)))
    loaded = load_career(path)
    assert loaded.version == SCHEMA_VERSION
    assert loaded.player.cash == career.player.cash
    assert loaded.player.projects == career.player.projects
    assert loaded == career
    rules.simulate_round(loaded, 0.12)


def test_every_old_version_has_a_migration():
    assert sorted(MIGRATIONS) == list(range(1, SCHEMA_VERSION))


@pytest.mark.parametrize(
    "content", ["", "not json", "[]", "{}", '{"version": "x"}', '{"version": 99}', '{"version": 1}', '{"version": 3}']
)
def test_bad_saves_raise_and_are_listed_with_a_reason(content):
    path = career_dir() / "bad.json"
    path.parent.mkdir(parents=True)
    path.write_text(content)
    with pytest.raises(SaveError):
        load_career(path)
    assert list_saves()[0].error
    assert path.read_text() == content, "a bad save must never be touched"


@given(st.dictionaries(st.text(max_size=5), st.integers() | st.text(max_size=5), max_size=4))
def test_migrate_only_ever_raises_save_errors(data):
    with contextlib.suppress(SaveError):
        migrate(data)
