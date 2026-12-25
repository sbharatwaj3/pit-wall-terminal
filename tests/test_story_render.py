import pytest
from rich.text import Text

from pitwall.replay import ReplayError, ReplayPlayer, list_replays, load_replay, save_replay
from pitwall.settings import Settings, load_settings, save_settings, settings_path
from pitwall.sim.engine import Race
from pitwall.sim.models import CommandKind, EventKind
from pitwall.sim.predictor import predict, snapshot
from pitwall.sim.tyres import Compound
from pitwall.story import COMMENTARY, DRIVER, ENGINEER, Commentary, Radio
from pitwall.ui import render
from pitwall.ui.palette import PALETTES, get_palette
from pitwall.ui.report import PAGES

from .conftest import TRACK_IDS, make_config

P = PALETTES["midnight"]
S = Settings()
MINE = {4: "A", 5: "B"}


@pytest.fixture(scope="module")
def mid_race() -> Race:
    race = Race(make_config("samaar", seed=3, laps=25, controlled=[4, 5]))
    race.run_until(900)
    return race


def rows(text: Text) -> list[str]:
    return text.plain.split("\n")


# -- stories ----------------------------------------------------------------------------------


def test_radio_is_varied_and_deterministic(full_race):
    a, b = Radio(full_race, [0, 1, 2, 3]), Radio(full_race, [0, 1, 2, 3])
    a.update(full_race)
    b.update(full_race)
    assert a.messages == b.messages and len(a.messages) > 10
    texts = [m.text for m in a.messages]
    assert len(set(texts)) > len(texts) * 0.5
    assert not any("{" in t for t in texts)


def test_radio_only_talks_about_our_cars(full_race):
    radio = Radio(full_race, [7])
    radio.update(full_race)
    code = full_race.cars[7].entry.code
    assert {m.speaker for m in radio.messages} <= {"ENG", code}


def test_orders_are_acknowledged():
    race = Race(make_config(controlled=[4]))
    radio = Radio(race, [4])
    race.run_until(30)
    race.command(4, CommandKind.ENGINE, "push")
    race.tick()
    assert any("ngine push" in m.text for m in radio.update(race))


def test_commentary_covers_the_race(full_race):
    tv = Commentary(full_race)
    tv.update(full_race)
    assert "wins" in " ".join(m.text for m in tv.lines) or "Victory" in " ".join(m.text for m in tv.lines)
    assert not any("{" in m.text for m in tv.lines)


@pytest.mark.parametrize("table", [DRIVER, ENGINEER, COMMENTARY])
def test_templates_only_use_known_fields(table):
    known = dict.fromkeys(
        ["where", "other", "tyre", "value", "why", "seconds", "count", "time", "note", "Note", "car", "track"], "x"
    )
    for options in table.values():
        for template in options:
            assert template.format(**known)


# -- drawing ----------------------------------------------------------------------------------


@pytest.mark.parametrize("width,height", [(36, 21), (59, 30), (100, 21), (36, 8)])
def test_tower_fits_exactly(mid_race, width, height):
    lines = rows(render.tower(mid_race, P, width, height, MINE, 4))
    assert len(lines) == min(height, 21)
    assert all(len(line) == width for line in lines)


def test_tower_shows_order_and_badges(mid_race):
    lines = rows(render.tower(mid_race, P, 36, 21, MINE, 4))
    codes = [mid_race.cars[i].entry.code for i in mid_race.ranking()]
    assert [line[4:7] for line in lines[1:]] == codes
    assert sum("►" in line for line in lines) == 1


@pytest.mark.parametrize("track_id", TRACK_IDS)
@pytest.mark.parametrize("size", [(44, 9), (90, 30)])
def test_maps_draw_every_track(track_id, size):
    race = Race(make_config(track_id, laps=5, controlled=[4, 5]))
    race.run_until(40)
    text = render.track_map(race, race.track, P, *size, MINE)
    lines = rows(text)
    assert len(lines) == size[1] and all(len(line) == size[0] for line in lines)
    assert "A" in text.plain or "B" in text.plain
    assert sum(0x2800 < ord(c) < 0x2900 for c in text.plain) > 40


def test_map_survives_tiny_sizes(mid_race):
    assert render.track_map(mid_race, mid_race.track, P, 3, 1, MINE).plain == ""


@pytest.mark.parametrize("width,height", [(44, 4), (60, 9), (30, 4)])
def test_driver_panel(mid_race, width, height):
    text = render.driver_panel(mid_race, mid_race.cars[4], "A", P, S, width, height, True, "S now")
    lines = rows(text)
    assert len(lines) == height and all(len(line) <= width for line in lines)
    assert "wear" in lines[1] and "Fuel" in lines[2]


def test_panel_for_a_retired_car(mid_race):
    import copy

    car = copy.copy(mid_race.cars[4])
    from pitwall.sim.models import Status

    car.status, car.out_reason = Status.OUT, "gearbox"
    assert "gearbox" in render.driver_panel(mid_race, car, "A", P, S, 44, 4, False).plain


@pytest.mark.parametrize("width", [40, 80])
def test_predictor_panel(mid_race, width):
    forecasts = predict(snapshot(mid_race), 4, sims=40)
    text = render.predictor(forecasts, P, "XXX", width, 11).plain
    assert "Box now" in text and "Stay out" in text and "%" in text
    assert "Crunching" in render.predictor([], P, "XXX", width, 5, True).plain


def test_header_weather_ticker_widths(mid_race):
    for width in (80, 130):
        assert render.header(mid_race, P, S, width, 4, False, "x" * 60).cell_len == width
        assert render.ticker([], P, width).cell_len == width
    assert "rain %" in render.weather_panel(mid_race, P, S, 44, 9).plain


def test_bar_and_spark():
    assert render.bar(0.5, 10, "red", "black").plain == "█████     "
    assert render.bar(9, 4, "red", "black").plain == "████"
    assert render.spark([1, 2, 3], 5) == "  ▁▄█"
    assert render.spark([], 3) == "   "


@pytest.mark.parametrize("name,page", PAGES)
@pytest.mark.parametrize("width", [60, 78, 140])
def test_report_pages(full_race, name, page, width):
    text = page(full_race, P, width, {0, 1})
    assert len(text.plain) > 40
    assert max(len(line) for line in rows(text)) <= width + 14


def test_strategy_chart_lists_everyone(full_race):
    text = dict(PAGES)["Tyres"](full_race, P, 80, set()).plain
    assert all(c.entry.code in text for c in full_race.cars)


@pytest.mark.parametrize("name", list(PALETTES))
def test_palettes_are_legible(name):
    def lum(color: str) -> float:
        parts = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    p = PALETTES[name]
    for attr in ("fg", "good", "warn", "bad", "accent", "best", "zone", *[c.value for c in Compound]):
        a, b = sorted((lum(getattr(p, attr)), lum(p.bg)), reverse=True)
        assert (a + 0.05) / (b + 0.05) >= 4.5, f"{attr} is hard to read in {name}"


def test_accessible_setting_wins():
    assert get_palette("amber", accessible=True).symbols
    assert get_palette("nonsense").name == "midnight"
    assert len(PALETTES) >= 3


# -- settings ---------------------------------------------------------------------------------


def test_settings_round_trip():
    save_settings(Settings(theme="amber", units="imperial", speed=16))
    assert load_settings() == Settings(theme="amber", units="imperial", speed=16)


@pytest.mark.parametrize("content", ["", "{", '{"speed": 99}', "[]"])
def test_damaged_settings_fall_back(content):
    settings_path().parent.mkdir(parents=True)
    settings_path().write_text(content)
    assert load_settings() == Settings()


def test_units():
    imperial = Settings(units="imperial")
    assert imperial.temp(100) == "212°F" and Settings().temp(100) == "100°C"
    assert "mi" in imperial.distance(5) and "mph" in imperial.speed_text(50) and "lb" in imperial.weight(10)


# -- replays ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def played() -> Race:
    race = Race(make_config("loch_verrin", seed=12, laps=10, controlled=[4, 5], weather="changeable"))
    race.run_until(200)
    race.command(4, CommandKind.PIT, "inter")
    race.run_until(300)
    race.command(5, CommandKind.ENGINE, "push")
    return race.run()


def test_replay_file_round_trip(played):
    path = save_replay(played)
    second = save_replay(played)
    assert path != second
    config, decisions, fingerprint = load_replay(path)
    player = ReplayPlayer(config, decisions, fingerprint)
    assert player.matches
    assert player.seek(player.end).fingerprint() == played.fingerprint()
    assert {i.path for i in list_replays()} == {path, second}
    assert list_replays()[0].laps == 10


def test_scrubbing_lands_on_the_same_state_from_any_direction(played):
    player = ReplayPlayer(played.config, played.decisions)
    direct = Race(played.config, played.decisions)
    direct.run_until(432.0)
    player.seek(700)
    race = player.seek(432.0)
    assert race.time == direct.time
    assert race.gaps() == direct.gaps()
    assert [race.progress(c) for c in race.cars] == [direct.progress(c) for c in direct.cars]


def test_jumping_to_laps_and_events(played):
    player = ReplayPlayer(played.config, played.decisions)
    race = player.seek_lap(5)
    assert race.leader_lap in (3, 4)
    e = player.next_event(0)
    assert e is not None and e.time > 0
    assert player.previous_event(player.end) is not None
    assert player.previous_event(0) is None
    assert player.seek(1e9).finished and player.seek(-5).time == 0


def test_a_tampered_replay_is_noticed(played):
    player = ReplayPlayer(played.config, played.decisions[:-1], played.fingerprint())
    assert not player.matches


@pytest.mark.parametrize("content", ["", "{}", '{"version": 99}', '{"version": 1, "config": {}, "decisions": []}'])
def test_bad_replay_files(tmp_path, content):
    path = tmp_path / "x.json"
    path.write_text(content)
    with pytest.raises(ReplayError):
        load_replay(path)
    assert list_replays(tmp_path) == []


# -- predictor --------------------------------------------------------------------------------


def test_predictor_is_repeatable_and_sane(mid_race):
    snap = snapshot(mid_race)
    a, b = predict(snap, 4), predict(snap, 4)
    assert a == b
    assert [f.mean for f in a] == sorted(f.mean for f in a)
    for f in a:
        assert 1 <= f.best <= f.mean + 0.5 and f.worst <= 20
        assert sum(f.histogram) == pytest.approx(1.0)
        assert 0 <= f.win <= f.podium <= f.points <= 1


def test_predictor_prefers_leaders_to_backmarkers(mid_race):
    order = [i for i in mid_race.ranking() if mid_race.cars[i].active]
    snap = snapshot(mid_race)
    front, back = predict(snap, order[0], 60)[0], predict(snap, order[-1], 60)[0]
    assert front.mean < back.mean


def test_predictor_wants_rain_tyres_in_the_rain():
    race = Race(make_config("tamarind", seed=2, laps=20, controlled=[4], weather="storm", incidents=0))
    while race.weather.mean_water() < 0.35 and not race.finished:
        race.run_until(race.time + 20)
    options = {f.label: f for f in predict(snapshot(race), 4)}
    assert not options["Box now"].plan.stops[0][1].is_dry
    assert options["Box now"].mean <= options["Stay out"].mean


def test_predictor_knows_the_price_of_breaking_the_compound_rule():
    race = Race(make_config("port_caldera", seed=8, laps=30, controlled=[6], incidents=0))
    race.run_until(race.track.base_lap * 17)
    assert not race.cars[6].stops
    options = {f.label: f.mean for f in predict(snapshot(race), 6)}
    assert min(options["1 stop"], options["Box now"]) < options["Stay out"]


def test_predictor_ends_quietly(full_race):
    assert predict(snapshot(full_race), 0) == []


def test_undercut_events_exist(full_race):
    assert any(e.kind is EventKind.PIT_OUT for e in full_race.events)
