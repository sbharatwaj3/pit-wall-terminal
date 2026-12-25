"""Season Sim on the shipped snapshot: real data, no network."""

import json
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pytest

from pitwall import cli
from pitwall.f1 import pl
from pitwall.f1.bridge import circuit_facts, engine_places, grid_order, race_config, track_spec
from pitwall.f1.bundle import load_models, load_report, open_store
from pitwall.f1.calibrate import finishing_order, fit_logistic, fit_scale
from pitwall.f1.client import JolpicaClient
from pitwall.f1.features import build
from pitwall.f1.game import (
    GameError,
    League,
    free_name,
    list_saves,
    load_season,
    save_path,
    save_season,
    surprises,
)
from pitwall.f1.net import apply_scale
from pitwall.f1.report import calibration_svg, export_season, season_html, text_report, verdict
from pitwall.f1.seasonsim import Adjustments, Dynamics, simulate
from pitwall.f1.store import Store, fetch_season, validate
from pitwall.replay import ReplayPlayer
from pitwall.sim.engine import Race

SAMPLE = Path(__file__).parent / "data" / "jolpica_2014_2021.zip"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not use the network")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


@pytest.fixture
def store():
    with open_store() as s:
        yield s


# -- the data ------------------------------------------------------------------------------------------


def test_real_api_responses_load_and_validate(tmp_path):
    """The frozen raw sample covers double points (2014), sprints and half points (2021)."""
    with zipfile.ZipFile(SAMPLE) as z:
        z.extractall(tmp_path)
    client = JolpicaClient(tmp_path, offline=True)
    with Store(":memory:") as s:
        assert all(fetch_season(s, client, y, pits=False) for y in (2014, 2021))
        checks = {c.season: c for c in validate(s)}
        assert checks[2014].problems == checks[2021].problems == ()
        assert (checks[2014].events, checks[2021].events, checks[2021].sprints) == (19, 22, 60)
        assert s.standings(2021, "drivers")[0][:2] == ("max_verstappen", 395.5)
        assert s.standings(2014, "drivers")[0][:2] == ("hamilton", 384.0)


def test_snapshot_is_complete_and_correct(store):
    checks = validate(store)
    assert [c.season for c in checks] == list(range(2010, 2027))
    assert [c.problems for c in checks if c.problems] == []
    assert all(17 <= c.events <= 24 for c in checks)
    assert store.seasons()[-1] == 2026


def test_features_on_real_data_are_finite_and_leak_free(store):
    events = [e for e in store.events(2010, 2013) if e.done]
    info = store.drivers()
    clean = build(events, info, True)[0]
    assert all(np.isfinite(r.matrix()).all() for r in clean)
    for e in events[40:]:
        for x in e.entrants:
            x.classified, x.outcome, x.points = None, "retired", 0.0
    dirty = build(events, info, True)[0]
    assert all(np.array_equal(a.matrix(), b.matrix()) for a, b in zip(clean[:41], dirty[:41], strict=True))


# -- models and calibration ------------------------------------------------------------------------------


def test_past_seasons_get_models_that_never_saw_them(store):
    for season in range(2019, 2027):
        models = load_models(season, 2026)
        assert models.honest
        assert models.race_day.trained_through.startswith(str(season - 1))
    assert load_models(2027, 2026).race_day.trained_through.startswith("2026")
    assert not load_models(2012, 2026).honest


def test_shipped_model_beats_the_grid_on_unseen_races(store):
    """An independent spot check of the reported result, on the newest season."""
    rows, _ = build([e for e in store.events(2010, 2026) if e.done], store.drivers(), True)
    model = load_models(2026, 2026).race_day
    ours, grid = [], []
    for r in (r for r in rows if r.event.season == 2026):
        order = finishing_order(r)
        rank = lambda s: np.argsort(np.argsort(-s))
        ideal = np.arange(len(order))
        slots = np.array([e.grid or 30 for e in r.entrants], dtype=float)
        ours.append(np.corrcoef(rank(model.predict(r).strength[order]), ideal)[0, 1])
        grid.append(np.corrcoef(rank(-slots[order]), ideal)[0, 1])
    assert np.mean(ours) > np.mean(grid)


def test_temperature_recovers_a_known_scale():
    rng = np.random.default_rng(0)
    raws, orders = [], []
    for _ in range(300):
        s = rng.normal(0, 1.0, 20)
        place, _ = pl.sample_positions(s, np.zeros(20), 1, rng)
        raws.append(s * 2.5)
        orders.append(list(np.argsort(place[0])))
    t, stretch = fit_scale(raws, orders, (0.0, 0.5))
    assert t == pytest.approx(2.5, rel=0.12) and stretch == 0.0


def test_scale_keeps_the_order():
    s = np.array([3.0, 1.0, 0.5, -1.0, -2.0])
    out = apply_scale(s, 1.3, 1.0)
    assert (np.argsort(-out) == np.argsort(-s)).all() and out[0] - out[1] > (s[0] - s[1]) / 1.3


def test_logistic_calibration():
    rng = np.random.default_rng(1)
    z = rng.normal(-1, 1, 20_000)
    y = (rng.random(20_000) < 1 / (1 + np.exp(-(0.5 * z - 0.7)))).astype(float)
    a, b = fit_logistic(z, y)
    assert a == pytest.approx(0.5, abs=0.06) and b == pytest.approx(-0.7, abs=0.08)


def test_report_states_wins_and_losses():
    data = load_report()
    text = text_report(data)
    assert "StrengthNet" in text and "Grid order" in text and len(verdict(data)) >= 2
    assert data["race_day"]["StrengthNet"]["races"] == 115
    assert calibration_svg(data["calibration"]["win"], "x").count("<circle") == len(data["calibration"]["win"])


# -- season Monte Carlo -------------------------------------------------------------------------------------


def test_projection_is_reproducible_and_consistent(store):
    a = League.projection(store, seed=3).project(2000)
    b = League.projection(store, seed=3).project(2000)
    assert np.array_equal(a.driver_points, b.driver_points)
    assert sum(a.title().values()) == pytest.approx(1.0) and sum(a.team_title().values()) == pytest.approx(1.0)
    assert a.driver_points.sum(axis=1) == pytest.approx(a.team_points.sum(axis=1))
    per_season = 23 * 101 + 6 * 36  # 23 Grands Prix and 6 sprints
    assert (a.driver_points.sum(axis=1) <= per_season).all() and a.driver_points.sum(axis=1).mean() > 0.97 * per_season
    assert a.position_table().sum(axis=1) == pytest.approx(1.0)
    assert len(a.races) == 23 and all(r.win.sum() == pytest.approx(1.0) for r in a.races)


def test_ten_thousand_seasons_take_seconds(store):
    import time

    league = League.projection(store, seed=3)
    start = time.perf_counter()
    league.project(10_000)
    assert time.perf_counter() - start < 15


def test_what_if_changes_move_the_odds(store):
    league = League.projection(store, seed=3)
    before = league.project(2000)
    league.tune("alonso", strength=4.0)
    league.tune("norris", reliability=5.0)
    after = league.project(2000)
    assert after.expected()["alonso"] > before.expected()["alonso"] + 100
    assert after.expected()["norris"] < before.expected()["norris"]
    league.tune("alonso", strength=0.0)
    league.tune("norris", reliability=1.0)
    assert not league.game.edited


def test_momentum_widens_the_season(store):
    league = League.projection(store, seed=3)
    events = [league._blank(n) for n in range(1, 24)]
    still = Dynamics(0, 0, 0, 0, 0)
    args = (league.models.pre_weekend, league.history, events)
    calm = simulate(*args, sims=1500, seed=1, dynamics=still, adjust=Adjustments())
    wild = simulate(*args, sims=1500, seed=1, dynamics=Dynamics(0, 0, 0, 0, 0.8), adjust=Adjustments())
    assert wild.driver_points.std(axis=0).mean() > calm.driver_points.std(axis=0).mean() * 1.1


def test_finished_season_has_certain_odds(store):
    league = League.replay(store, 2021, 22, seed=1)
    league.reality()
    assert league.game.over and league.project(200).title()["max_verstappen"] == 1.0


# -- the game ---------------------------------------------------------------------------------------------------


def test_replay_with_real_results_reproduces_the_real_table(store):
    league = League.replay(store, 2022, 1, team="ferrari")
    while not league.game.over:
        league.reality()
    ours = [(s.id, s.points) for s in league.standings()]
    assert ours == [(d, p) for d, p, _ in league.real_table()][: len(ours)] or dict(ours) == {
        d: p for d, p, _ in league.real_table()
    }
    assert {s.id: s.points for s in league.standings("teams")} == {
        t: p for t, p, _ in store.standings(2022, "constructors")
    }


def test_replay_uses_the_real_grid_until_edited(store):
    league = League.replay(store, 2023, 5, team="aston_martin", seed=1)
    w = league.weekend()
    assert w.real_grid and next(e.grid for e in w.event.entrants if e.driver == "perez") == 1
    assert all(e.outcome == "" and e.classified is None for e in w.event.entrants), "the result must stay hidden"
    league.swap("alonso", "hamilton")
    assert not league.weekend().real_grid
    seats = {s.driver: s.team for s in league.game.seats}
    assert seats["alonso"] == "mercedes" and seats["hamilton"] == "aston_martin"


def test_save_round_trip_continues_identically(store):
    league = League.projection(store, "williams", seed=9)
    league.tune("williams", strength=1.0)
    league.quick()
    league.store_odds(league.project(300))
    path = save_season(league.game)
    again = League(store, load_season(path))
    assert again.game == league.game
    for _ in range(4):
        league.quick()
        again.quick()
    assert again.game.played == league.game.played
    assert np.array_equal(again.project(300).driver_points, league.project(300).driver_points)
    assert list_saves()[0].label.startswith("2027 projection")
    assert free_name("2027 projection") == "2027 projection 2"


@pytest.mark.parametrize("content", ["", "[]", "{}", '{"version": 1}', '{"version": 9}'])
def test_broken_season_saves(content):
    path = save_path("x")
    path.parent.mkdir(parents=True)
    path.write_text(content)
    with pytest.raises(GameError):
        load_season(path)
    assert list_saves()[0].error


def test_several_seasons_and_records(store):
    league = League.projection(store, "haas", seed=4)
    for expected in (2027, 2028):
        assert league.game.season == expected
        while not league.game.over:
            league.quick()
        league.next_season()
    assert [p.season for p in league.game.past] == [2027, 2028]
    records = league.records()
    assert sum(r[1] for r in records) == 2 and sum(r[2] for r in records) == 46
    a, b = (s.driver for s in league.game.seats if s.team == "haas")
    h = league.head_to_head(a, b)
    assert h[0] + h[1] == 46 and h[2] + h[3] == 46
    assert len(League(store, league.game).weekend().rows.rows) == 22


def test_editing_the_grid_by_file(store, tmp_path):
    league = League.projection(store, seed=1)
    path = tmp_path / "grid.json"
    league.write_lineup(path)
    data = json.loads(path.read_text())
    out = next(s for s in data["seats"] if s["driver"] == "stroll")
    out["driver"] = "vettel"
    data["calendar"] = data["calendar"][:5]
    path.write_text(json.dumps(data))
    league.apply_lineup(path)
    assert any(s.driver == "vettel" for s in league.game.seats) and len(league.game.calendar) == 5
    out["driver"] = "nobody_at_all"
    path.write_text(json.dumps(data))
    with pytest.raises(GameError, match="unknown driver"):
        league.apply_lineup(path)
    path.write_text("{")
    with pytest.raises(GameError):
        league.apply_lineup(path)


def test_errors_are_explained(store):
    with pytest.raises(GameError):
        League.replay(store, 1999)
    with pytest.raises(GameError):
        League.replay(store, 2020, 40)
    league = League.projection(store)
    with pytest.raises(GameError, match="no real result"):
        league.reality()
    with pytest.raises(GameError, match="pick a team"):
        league.config(True)
    with pytest.raises(GameError, match="races left"):
        league.next_season()


# -- the race engine bridge -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "circuit", ["monaco", "monza", "silverstone", "spa", "suzuka", "vegas", "madring", "interlagos"]
)
def test_real_circuits_become_raceable_tracks(store, circuit):
    from pitwall.sim.track import Track

    facts = circuit_facts(store, circuit)
    spec = track_spec(circuit, facts)
    track = Track(spec)
    assert len(track.corners) >= 4 and spec.overtake_zones and 40 <= spec.laps <= 80
    if facts.best_lap:
        assert track.base_lap == pytest.approx(facts.best_lap, rel=0.08)
    assert ("Stylised" in spec.description) == (facts.outline is None)


def test_monaco_is_harder_to_pass_at_than_monza(store):
    spec = {c: track_spec(c, circuit_facts(store, c)) for c in ("monaco", "monza")}
    assert spec["monaco"].overtaking < spec["monza"].overtaking


def _play(job):
    config, runs, seed = job
    return engine_places(config, runs, seed)


@pytest.mark.slow
def test_engine_races_follow_the_fast_sampler(store):
    """Watching must not distort the odds: compare many engine races with the model's distribution."""
    jobs, wants = [], []
    for season, round_ in ((2022, 13), (2024, 8), (2025, 14), (2026, 17)):
        league = League.replay(store, season, round_, seed=1)
        w = league.weekend()
        spec = track_spec(w.event.circuit, circuit_facts(store, w.event.circuit))
        config = race_config(w.rows, w.prediction, spec, league.names, 1)
        jobs += [(config, 40, k) for k in range(2)]
        o = grid_order(w.rows.entrants)
        wants.append(np.stack([w.odds.win[o], w.odds.podium[o], w.odds.expected[o] / 20, w.odds.dnf[o]], axis=1))
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(_play, jobs))
    got = []
    for i in range(0, len(parts), 2):
        place = np.concatenate([parts[i][0], parts[i + 1][0]])
        out = np.concatenate([parts[i][1], parts[i + 1][1]])
        alive = ~out
        columns = [((place == 1) & alive).mean(0), ((place <= 3) & alive).mean(0), place.mean(0) / 20, out.mean(0)]
        got.append(np.stack(columns, axis=1))
    a, b = np.concatenate(got), np.concatenate(wants)
    rmse = np.sqrt(((a - b) ** 2).mean(axis=0))
    assert rmse[0] < 0.07, "win probability"
    assert rmse[1] < 0.09, "podium probability"
    assert rmse[2] < 0.075, "mean finishing position (in twentieths of the field)"
    assert abs(a[:, 3].mean() - b[:, 3].mean()) < 0.03, "retirement rate"
    assert np.corrcoef(a[:, 2], b[:, 2])[0, 1] > 0.95
    slope = np.polyfit(b[:, 0], a[:, 0], 1)[0]
    assert 0.75 < slope < 1.3, "favourites must be neither too strong nor too weak"


def test_play_a_race_and_see_the_effect(store):
    league = League.replay(store, 2024, 10, team="mclaren", seed=2)
    config = league.config(play=True, distance=0.3)
    assert [config.entries[i].team_id for i in config.controlled] == ["mclaren"] * 2
    assert config.points[0] == 25 and config.fastest_lap_points == 1
    race = Race(config).run()
    played = league.record_race(race, played=True)
    assert played.how == "played" and played.ai_points is not None and played.my_expected > 5
    assert played.my_points == sum(r.points for r in race.classification() if r.team_id == "mclaren")
    assert len(surprises(played)) == 3
    assert league.game.round == 11


def test_season_races_can_be_replayed(store):
    config = League.projection(store, seed=2).config(play=False, distance=0.25)
    race = Race(config).run()
    assert ReplayPlayer(race.config, race.decisions, race.fingerprint()).matches


def test_retirement_risk_is_honoured():
    from tests.conftest import make_config

    base = make_config("samaar", laps=50)
    entries = [e.model_copy(update={"dnf_risk": 0.4 if i % 2 else 0.05}) for i, e in enumerate(base.entries)]
    _, out = engine_places(base.model_copy(update={"entries": entries}), 60)
    assert out[:, 1::2].mean() == pytest.approx(0.4, abs=0.06)
    assert out[:, ::2].mean() == pytest.approx(0.05, abs=0.03)


# -- a season in progress ---------------------------------------------------------------------------------------------


def test_update_continues_a_season_that_has_begun(monkeypatch, capsys):
    from pitwall.f1 import commands
    from pitwall.f1.game import load_season as load

    from .league import FakeApi, season_races

    races = season_races(2027, rounds=5)
    for r in races[2:]:  # only two races have been run so far
        r["Results"], r["QualifyingResults"] = [], []
    api = FakeApi({2027: races})
    monkeypatch.setattr(
        commands, "JolpicaClient", lambda cache, log: JolpicaClient(cache, fetch=api, sleep=lambda _: None, log=log)
    )
    monkeypatch.setattr(commands, "_this_year", lambda: 2027)
    assert cli.main(["update", "--sims", "200"]) == 0
    assert "after 2 of 5 rounds" in capsys.readouterr().out
    game = load(list_saves()[0].path)
    assert [p.how for p in game.played] == ["real", "real"] and len(game.calendar) == 5 and game.odds
    calls = len(api.calls)
    assert cli.main(["update", "--sims", "0"]) == 0
    assert len(api.calls) > calls, "an update must ask the API again, not trust the cache"


# -- exports and commands ------------------------------------------------------------------------------------------


def test_exports(store, tmp_path):
    league = League.projection(store, "ferrari", name="A <b>bold</b> year", seed=1)
    for _ in range(2):
        league.store_odds(league.project(200))
        league.quick()
    odds = league.project(300)
    csv_path, html_path = export_season(league, odds, tmp_path)
    lines = csv_path.read_text().splitlines()
    assert len(lines) == 23 and lines[0].startswith("driver,team,points_now")
    html = season_html(league, odds)
    assert "<b>bold" not in html and "<polyline" in html and html_path.exists()


def test_commands(capsys, tmp_path):
    assert cli.main(["season", "--headless", "--sims", "200", "--export", str(tmp_path)]) == 0
    assert "Constructors:" in capsys.readouterr().out
    assert cli.main(["season", "--headless", "--year", "2010"]) == 1
    assert "first season" in capsys.readouterr().err
    assert cli.main(["season", "--write-lineup", str(tmp_path / "l.json")]) == 0
    assert cli.main(["season", "--headless", "--sims", "100", "--lineup", str(tmp_path / "l.json")]) == 0
    assert cli.main(["data", "check"]) == 0
    assert cli.main(["data", "fetch", "--offline", "--seasons", "2030"]) == 1
    assert "not cached" in capsys.readouterr().err
