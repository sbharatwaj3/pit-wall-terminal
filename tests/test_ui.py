"""Pilot tests: drive the real app with key presses, headless."""

import json

import pytest
from textual.widgets import OptionList

from pitwall.career.save import list_saves, load_career
from pitwall.replay import list_replays
from pitwall.session import RaceSession
from pitwall.settings import Settings, load_settings
from pitwall.sim.engine import Race
from pitwall.sim.fuel import EngineMode, FuelMode
from pitwall.sim.models import CommandKind, Flag, Instruction
from pitwall.sim.tyres import Compound
from pitwall.stats.db import StatsDB
from pitwall.ui import career as career_ui
from pitwall.ui import extras, menus
from pitwall.ui.app import PitWallApp
from pitwall.ui.base import Confirm
from pitwall.ui.help import HelpScreen
from pitwall.ui.race import RaceScreen

from .conftest import make_config

SIZES = [(80, 24), (120, 30), (170, 48)]


def app(**kw) -> PitWallApp:
    return PitWallApp(Settings(**kw))


def session(crews=((4, 5),), **kw) -> RaceSession:
    kw.setdefault("laps", 8)
    crews = [list(c) for c in crews]
    return RaceSession.from_config(make_config(controlled=[i for c in crews for i in c], **kw), crews)


def screen_text(a: PitWallApp) -> str:
    """What is on the terminal, as plain text."""
    width, height = a.size
    lines = [strip.text for strip in a.screen._compositor.render_strips()]
    assert len(lines) == height and all(len(line) <= width for line in lines)
    return "\n".join(lines)


async def choose(pilot, key: str) -> None:
    menu = pilot.app.screen.query_one(OptionList)
    menu.highlighted = menu.get_option_index(key)
    await pilot.press("enter")
    await pilot.pause()


# -- menus -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("size", SIZES)
async def test_main_menu(size):
    a = app()
    async with a.run_test(size=size) as pilot:
        await pilot.pause()
        text = screen_text(a)
        assert "Quick Race" in text and "Career" in text and "Quit" in text


@pytest.mark.parametrize(
    "key,kind",
    [
        ("quick", menus.QuickRace),
        ("career", career_ui.CareerMenu),
        ("challenge", extras.ChallengeMenu),
        ("tutorial", RaceScreen),
        ("hotseat", extras.HotSeat),
        ("replays", extras.ReplayMenu),
        ("stats", extras.Statistics),
        ("tracks", extras.Circuits),
        ("settings", extras.SettingsScreen),
        ("help", HelpScreen),
    ],
)
async def test_every_menu_entry_opens_and_closes(key, kind):
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, key)
        assert isinstance(a.screen, kind)
        await pilot.press("escape")
        await pilot.pause()
        if kind is RaceScreen:
            assert isinstance(a.screen, Confirm)
            await pilot.press("y")
            await pilot.pause()
        assert isinstance(a.screen, menus.MainMenu)


async def test_quick_race_from_menu_to_report():
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "quick")
        await pilot.press("right")  # preset: Sunday Sprint
        assert a.screen.form["length"].value == 25
        await pilot.press("enter")
        await pilot.pause()
        race = a.screen.race
        assert len(race.config.controlled) == 2
        await pilot.press("end")
        assert race.finished
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(a.screen, menus.ReportScreen)
        for _ in range(7):
            await pilot.press("right")
            screen_text(a)
        await pilot.press("x")
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(a.screen, menus.QuickRace)
    assert len(list_replays()) == 1
    with StatsDB() as db:
        assert db.race_count() == 1


# -- the race screen ----------------------------------------------------------------------------------


@pytest.mark.parametrize("size", [*SIZES, (60, 16), (240, 70)])
async def test_race_screen_renders_at_any_size(size):
    a = app()
    async with a.run_test(size=size) as pilot:
        a.start_race(session())
        await pilot.pause(0.2)
        a.screen.race.run_until(300)
        a.screen.refresh_panes()
        await pilot.pause()
        text = screen_text(a)
        assert "LAP" in text and "CAR" in text and "GREEN" in text
        for _ in range(4):
            await pilot.press("v")
            await pilot.pause()
            screen_text(a)


async def test_controls_reach_the_engine():
    a = app()
    async with a.run_test() as pilot:
        s = session()
        a.start_race(s)
        await pilot.pause()
        car = s.race.cars[4]
        await pilot.press("e")
        assert car.engine is EngineMode.CONSERVE
        await pilot.press("e", "f")
        assert car.engine is EngineMode.PUSH and car.fuel_mode is FuelMode.SAVE
        await pilot.press("u")
        assert car.instruction is Instruction.PUSH
        await pilot.press("p", "h")
        assert car.pit_request is Compound.HARD
        await pilot.pause()
        assert "BOX→H" in screen_text(a)
        await pilot.press("p", "x")
        assert car.pit_request is None
        await pilot.press("p", "escape")
        assert car.pit_request is None and not isinstance(a.screen, Confirm)
        await pilot.press("tab", "t")
        assert s.race.cars[5].instruction is Instruction.LET_BY and car.instruction is Instruction.PUSH
        await pilot.press("a")
        assert 5 in s.race.auto
        await pilot.press("r")
        assert s.race.precise_forecast


async def test_pause_speed_and_time():
    a = app(speed=1)
    async with a.run_test() as pilot:
        a.start_race(session())
        await pilot.pause()
        screen = a.screen
        await pilot.press("space")
        before = screen.race.time
        screen.advance(2.0)
        assert screen.paused and screen.race.time == before
        await pilot.press("space", "4")
        assert screen.speed == 16 and not screen.paused
        before = screen.race.time
        screen.advance(1.0)
        assert screen.race.time - before == pytest.approx(16.0, abs=2.0)


async def test_help_stops_the_clock():
    a = app(speed=16)
    async with a.run_test() as pilot:
        a.start_race(session())
        await pilot.pause()
        race = a.screen.race
        await pilot.press("question_mark")
        await pilot.pause()
        assert isinstance(a.screen, HelpScreen)
        before = race.time
        await pilot.pause(0.4)
        assert race.time == before


async def test_big_news_slows_the_race_down():
    a = app(speed=16)
    async with a.run_test() as pilot:
        a.start_race(session())
        await pilot.pause()
        a.screen.race._safety_car(a.screen.race.time)
        a.screen.advance(0.1)
        assert a.screen.speed == 1
        assert a.screen.race.flag is Flag.SC


async def test_predictor_arrives_in_the_background():
    a = app()
    async with a.run_test(size=(170, 48)) as pilot:
        a.start_race(session(laps=20))
        for _ in range(60):
            await pilot.pause(0.05)
            if a.screen.forecasts:
                break
        assert a.screen.forecasts[4]
        a.screen.refresh_panes()
        await pilot.pause()
        assert "Box now" in screen_text(a)


async def test_leaving_a_race_asks_first():
    a = app()
    async with a.run_test() as pilot:
        a.start_race(session())
        await pilot.pause()
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(a.screen, Confirm)
        await pilot.press("n")
        await pilot.pause()
        assert isinstance(a.screen, RaceScreen)


async def test_hot_seat_split_controls():
    a = app()
    async with a.run_test(size=(100, 30)) as pilot:
        s = session(crews=((2, 3), (8, 9)))
        a.start_race(s)
        await pilot.pause()
        await pilot.press("w", "w")  # player 1: medium -> hard -> inter
        await pilot.press("s")
        assert s.race.cars[2].pit_request is Compound.INTER and s.race.cars[8].pit_request is None
        await pilot.press("s")
        assert s.race.cars[2].pit_request is None
        await pilot.press("u", "k", "o", "l", "p")  # player 2 works on the second car
        car = s.race.cars[9]
        assert car.pit_request is Compound.MEDIUM and car.engine is EngineMode.CONSERVE
        assert car.fuel_mode is FuelMode.SAVE and car.instruction is Instruction.PUSH
        assert s.race.cars[2].engine is EngineMode.STANDARD
        await pilot.press("k")
        await pilot.pause()
        text = screen_text(a)
        assert "Player 1" in text and "Player 2" in text and "P2" in text


async def test_hot_seat_needs_two_teams():
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "hotseat")
        a.screen.form["team2"].select(a.screen.form["team"].value)
        await pilot.press("enter")
        assert isinstance(a.screen, extras.HotSeat)
        a.screen.form["team2"].select("veloq")
        await pilot.press("enter")
        await pilot.pause()
        assert len(a.screen.session.crews) == 2


# -- replays -------------------------------------------------------------------------------------------


async def test_replay_scrubbing():
    race = Race(make_config(laps=8, controlled=[4, 5], seed=5))
    race.run_until(100)
    race.command(4, CommandKind.PIT, "hard")
    race.run()
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        a.record_race(race, "quick")
        await choose(pilot, "replays")
        await pilot.press("enter")
        await pilot.pause()
        screen = a.screen
        await pilot.press("space")
        start = screen.race.time
        await pilot.press("right", "right")
        assert screen.race.time == pytest.approx(start + 60, abs=1)
        await pilot.press("left")
        assert screen.race.time == pytest.approx(start + 30, abs=1)
        await pilot.press("right_square_bracket")
        assert screen.race.leader_lap >= 0
        lap = screen.race.leader_lap
        await pilot.press("right_square_bracket", "right_square_bracket", "right")
        assert screen.race.leader_lap >= lap + 1
        await pilot.press("e")
        assert len(screen.race.decisions) <= 1, "a replay ignores strategy keys"
        assert "REPLAY" in screen_text(a)
        await pilot.press("end")
        assert screen.race.finished and screen.race.fingerprint() == race.fingerprint()
        await pilot.press("home")
        assert screen.race.time == 0


# -- tutorial --------------------------------------------------------------------------------------------


async def test_tutorial_can_be_completed_with_the_keyboard():
    a = app(speed=16)
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "tutorial")
        screen = a.screen
        coach = screen.session.coach
        assert screen.speed == 1
        assert "pit wall" in coach.text(screen)
        keys = ["space", "space", "3", "tab", "e", "e", "f", "u", "v", "r"]
        expected = [1, 2, 3, 4, 4, 5, 6, 7, 8, 9]
        for key, step in zip(keys, expected, strict=True):
            await pilot.press(key)
            coach.text(screen)
            assert coach.step == step, f"after {key}"
        await pilot.press("p", "s")
        coach.text(screen)
        assert coach.step == 10
        while not screen.race.finished:
            screen.race.run_until(screen.race.time + 60)
            coach.text(screen)
        coach.text(screen)
        assert coach.finished


# -- challenges, settings, circuits, stats -----------------------------------------------------------------


async def test_challenge_flow():
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "challenge")
        assert "Dark Clouds" in screen_text(a)
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert "GOAL" in screen_text(a)
        await pilot.press("end", "enter")
        await pilot.pause()
        assert isinstance(a.screen, menus.ReportScreen)


async def test_settings_are_applied_and_saved():
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "settings")
        await pilot.press("right")
        assert a.theme == "pw-amber"
        await pilot.press("down", "right", "down", "right")
        assert a.theme == "pw-contrast" and a.palette.symbols
        await pilot.pause()
        screen_text(a)
    stored = load_settings()
    assert (stored.theme, stored.accessible, stored.units) == ("amber", True, "imperial")


@pytest.mark.parametrize("theme", ["midnight", "amber", "daylight", "forest", "contrast"])
async def test_race_in_every_theme(theme):
    a = app(theme=theme, units="imperial")
    async with a.run_test() as pilot:
        a.start_race(session())
        await pilot.pause(0.15)
        assert "°F" in screen_text(a)


async def test_accessible_map_uses_numbers_instead_of_dots():
    a = app(accessible=True)
    async with a.run_test() as pilot:
        a.start_race(session())
        await pilot.pause()
        a.screen.race.run_until(200)
        a.screen.refresh_panes()
        await pilot.pause()
        text = screen_text(a)
        assert "●" not in text and "=" in text


async def test_generate_and_keep_a_circuit():
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "tracks")
        await pilot.press("s")
        await pilot.press("g")
        name = a.screen.generated.spec.name
        await pilot.press("s")
        await pilot.pause()
        assert name in screen_text(a)
        await pilot.press("escape")
        await choose(pilot, "quick")
        assert name in [text for _, text in a.screen.form["track"].options]


async def test_statistics_pages():
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        a.record_race(Race(make_config(laps=5)).run(), "quick")
        await choose(pilot, "stats")
        seen = []
        for _ in range(5):
            await pilot.pause()
            seen.append(screen_text(a))
            await pilot.press("right")
        assert "WINS" in seen[0] and "LAP RECORD" in seen[2] and "HEAD TO HEAD" in seen[3]
        await pilot.press("a", "b")


# -- career --------------------------------------------------------------------------------------------------


async def test_full_career_weekend():
    a = app(race_length=25)
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "career")
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("enter")  # begin with the defaults
        await pilot.pause()
        assert isinstance(a.screen, career_ui.Headquarters)
        for key in ("standings", "calendar", "finance", "develop"):
            menu = a.screen.query_one("#hq-menu", OptionList)
            menu.highlighted = menu.get_option_index(key)
            await pilot.pause()
            screen_text(a)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(a.screen, career_ui.Development)
        await pilot.press("enter")
        assert a.screen.career.player.projects
        await pilot.press("escape")
        await pilot.pause()
        await choose(pilot, "parts")
        await pilot.press("enter")
        assert a.screen.career.weekend.fresh_parts
        await pilot.press("escape")
        await pilot.pause()
        await choose(pilot, "sponsor")
        await pilot.press("down", "down", "enter", "escape")
        await pilot.pause()
        await choose(pilot, "go")
        assert isinstance(a.screen, career_ui.Practice)
        await pilot.press("enter")
        await pilot.pause()
        assert "TYRE KNOWLEDGE" in screen_text(a)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(a.screen, career_ui.QualifyingScreen)
        for _ in range(3):
            await pilot.press("enter")
            await pilot.pause()
        assert a.screen.session.finished
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(a.screen, career_ui.RaceBriefing)
        assert "STARTING GRID" in screen_text(a)
        await pilot.press("enter")
        await pilot.pause()
        assert a.screen.session.tyre_bias
        await pilot.press("end", "enter")
        await pilot.pause()
        assert isinstance(a.screen, menus.ReportScreen)
        await pilot.press("escape")
        await pilot.pause()
        assert "Prize money" in screen_text(a)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(a.screen, career_ui.Headquarters)
        await pilot.press("x")
        await pilot.press("escape")
        await pilot.pause()
        assert isinstance(a.screen, career_ui.CareerMenu)
    saved = load_career(list_saves()[0].path)
    assert saved.round == 1 and saved.results


async def test_season_end_and_market():
    from pitwall.career import season as rules
    from pitwall.career.save import save_career

    c = rules.new_career("Finale", "kestrel", 4)
    while not c.season_over:
        rules.simulate_round(c, 0.12)
    for d in c.team_drivers("kestrel"):
        d.contract = 1
    save_career(c)
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "career")
        await choose(pilot, "0")
        await choose(pilot, "go")
        assert isinstance(a.screen, career_ui.SeasonReport)
        assert "CHAMPIONS" in screen_text(a)
        await pilot.press("enter")
        await pilot.pause()
        market = a.screen
        assert isinstance(market, career_ui.WinterMarket)
        assert market.career.team_drivers("kestrel") == []
        for _ in range(12):
            await pilot.press("plus")
        await pilot.press("y", "enter")
        await pilot.press("n")
        await pilot.pause()
        assert isinstance(a.screen, career_ui.Headquarters)
        assert a.screen.career.season == 2
        assert len(a.screen.career.team_drivers("kestrel")) == 2
        screen_text(a)


async def test_broken_save_is_shown_not_opened():
    from pitwall.career.save import career_dir

    career_dir().mkdir(parents=True)
    (career_dir() / "bad.json").write_text(json.dumps({"version": 99}))
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "career")
        assert "unreadable" in screen_text(a)
