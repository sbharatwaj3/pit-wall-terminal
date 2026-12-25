"""Pilot tests for the Season Sim screens."""

import pytest

from pitwall.f1.game import list_saves, load_season
from pitwall.replay import list_replays
from pitwall.sim.models import CommandKind
from pitwall.ui import season as ui
from pitwall.ui.menus import MainMenu, ReportScreen
from pitwall.ui.race import RaceScreen
from tests.test_ui import app, choose, screen_text


@pytest.fixture(autouse=True)
def _few_sims(monkeypatch):
    monkeypatch.setattr(ui, "SIMS", 300)


async def settle(pilot) -> None:
    """Wait for the background Monte Carlo."""
    for _ in range(200):
        await pilot.pause(0.03)
        hubs = [s for s in pilot.app.screen_stack if isinstance(s, ui.SeasonHub)]
        if hubs and not hubs[0].computing:
            await pilot.pause(0.05)
            return
    raise AssertionError("the odds never arrived")


async def open_projection(pilot):
    await pilot.pause()
    await choose(pilot, "season")
    await choose(pilot, "projection")
    form = pilot.app.screen.query_one("#form")
    form["team"].select("williams")
    await pilot.press("enter")
    await settle(pilot)


@pytest.mark.parametrize("size", [(80, 24), (150, 45)])
async def test_projection_from_menu_to_second_race(size):
    a = app()
    async with a.run_test(size=size) as pilot:
        await open_projection(pilot)
        hub = a.screen
        assert isinstance(hub, ui.SeasonHub) and "DRIVERS' TITLE" in screen_text(a)
        for _ in range(9):
            await pilot.press("down")
            await pilot.pause()
            screen_text(a)
        await choose(pilot, "go")
        assert isinstance(a.screen, ui.RaceCard) and "PREDICTION" in screen_text(a)
        await pilot.press("q")
        await settle(pilot)
        await pilot.pause(0.4)
        assert isinstance(a.screen, ui.AfterRace) and "EXPECTED" in screen_text(a)
        await pilot.press("enter")
        await pilot.pause()
        assert a.screen is hub and len(hub.game.played) == 1 and len(hub.game.odds) == 2
        await pilot.press("x")
        await pilot.press("escape")
        await pilot.pause()
    assert len(load_season(list_saves()[0].path).played) == 1


async def test_taking_the_pit_wall_in_a_replay():
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "season")
        await choose(pilot, "replay")
        form = a.screen.query_one("#form")
        await pilot.press("right", "right", "right")  # 2026 -> 2023
        assert form["year"].value == 2023
        form["round"].select(21)
        form["team"].select("ferrari")
        await pilot.press("enter")
        await settle(pilot)
        hub = a.screen
        assert len(hub.game.played) == 20
        await choose(pilot, "go")
        assert "real grid" in screen_text(a)
        await pilot.press("l", "l", "p")
        await pilot.pause(0.2)
        assert isinstance(a.screen, RaceScreen)
        race = a.screen.race
        assert len(race.controlled) == 2 and race.config.laps < 25
        await pilot.press("e", "end")
        assert race.finished and any(d.kind is CommandKind.ENGINE for d in race.decisions)
        await pilot.press("enter")
        await pilot.pause()
        assert isinstance(a.screen, ReportScreen)
        await pilot.press("escape")
        await settle(pilot)
        await pilot.press("end")
        await pilot.pause(0.4)
        assert hub.game.played[-1].how == "played"
        await pilot.press("home")
        await pilot.press("escape")
        await pilot.pause()
        await choose(pilot, "reality")
        assert "REALLY" in screen_text(a)
    assert len(list_replays()) == 1


async def test_watching_gives_no_control():
    a = app()
    async with a.run_test() as pilot:
        await open_projection(pilot)
        await choose(pilot, "go")
        await pilot.press("w")
        await pilot.pause(0.2)
        race = a.screen.race
        assert race.controlled == set()
        await pilot.press("e", "p", "s")
        assert race.decisions == []
        assert "WATCHING" in screen_text(a) or "not possible" in screen_text(a)
        assert "ALB" in screen_text(a) or "SAI" in screen_text(a)


async def test_what_if_screen():
    a = app()
    async with a.run_test() as pilot:
        await open_projection(pilot)
        hub = a.screen
        await choose(pilot, "whatif")
        await pilot.press("right", "right", "plus")
        assert list(hub.game.strength.values()) == [0.5] and list(hub.game.reliability.values()) == [1.25]
        before = {s.driver: s.team for s in hub.game.seats}
        await pilot.press("down", "s", "down", "down", "down", "s")
        after = {s.driver: s.team for s in hub.game.seats}
        assert sum(before[d] != after[d] for d in before) == 2
        await pilot.press("h")
        assert set(before) != {s.driver for s in hub.game.seats}
        await pilot.press("e", "i")
        screen_text(a)
        await pilot.press("escape")
        await settle(pilot)
        assert a.screen is hub


async def test_model_screen_and_way_back():
    a = app()
    async with a.run_test() as pilot:
        await pilot.pause()
        await choose(pilot, "season")
        await choose(pilot, "model")
        text = screen_text(a)
        assert "StrengthNet" in text and "Grid order" in text
        await pilot.press("escape", "escape")
        await pilot.pause()
        assert isinstance(a.screen, MainMenu)


async def test_finish_a_season_and_start_the_next():
    a = app()
    async with a.run_test() as pilot:
        await open_projection(pilot)
        hub = a.screen
        await pilot.press("f")
        await pilot.pause()
        await pilot.press("y")
        await settle(pilot)
        assert hub.game.over and "champion" in screen_text(a)
        await choose(pilot, "go")
        await settle(pilot)
        assert hub.game.season == 2028 and not hub.game.played and len(hub.game.past) == 1


async def test_tower_never_hides_your_cars_on_a_big_grid():
    a = app()
    async with a.run_test(size=(80, 24)) as pilot:
        await open_projection(pilot)
        await choose(pilot, "go")
        await pilot.press("p")
        await pilot.pause(0.2)
        race = a.screen.race
        assert len(race.cars) == 22
        for t in (60, 400, 900):
            race.run_until(t)
            a.screen.refresh_panes()
            await pilot.pause()
            text = screen_text(a)
            assert all(f"{race.cars[i].entry.code}{b}" in text for i, b in a.screen.session.badges.items())
