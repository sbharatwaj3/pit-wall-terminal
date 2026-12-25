"""The Textual application: owns settings, theme and navigation."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from datetime import datetime

from textual.app import App
from textual.binding import Binding

from ..replay import save_replay
from ..session import RaceSession
from ..settings import Settings, load_settings, save_settings
from ..sim.engine import Race
from .base import Confirm
from .palette import PALETTES, Palette, get_palette


class PitWallApp(App[None]):
    TITLE = "Pit Wall"
    CSS_PATH = "pitwall.tcss"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [Binding("ctrl+q", "quit", "Quit", show=False, priority=True)]

    def __init__(self, settings: Settings | None = None, start: str = "") -> None:
        super().__init__()
        self.start = start
        self.settings = settings or load_settings()
        for palette in PALETTES.values():
            self.register_theme(palette.theme())
        self.apply_theme()

    @property
    def palette(self) -> Palette:
        return get_palette(self.settings.theme, self.settings.accessible)

    def apply_theme(self) -> None:
        self.theme = f"pw-{self.palette.name}"

    def store_settings(self) -> None:
        self.apply_theme()
        try:
            save_settings(self.settings)
        except OSError as exc:
            self.notify(f"Settings not saved: {exc}", severity="error")

    def on_mount(self) -> None:
        from .menus import MainMenu

        menu = MainMenu()
        self.push_screen(menu)
        if self.start:
            self.call_after_refresh(menu.open, self.start)

    # -- navigation helpers -------------------------------------------------------------------
    def confirm(self, text: str, yes: Callable[[], object]) -> None:
        def done(answer: bool | None) -> None:
            if answer:
                yes()

        self.push_screen(Confirm(text), done)

    def show_help(self, topic: str = "race") -> None:
        from .help import HelpScreen

        self.push_screen(HelpScreen(topic))

    def start_race(self, session: RaceSession) -> None:
        from .race import RaceScreen

        self.push_screen(RaceScreen(session))

    def show_report(self, race: Race, mine: list[int], after: Callable[[], object] | None = None) -> None:
        from .menus import ReportScreen

        self.push_screen(ReportScreen(race, mine, after))

    def record_race(self, race: Race, mode: str, stats: bool = True) -> None:
        """Save the replay and, unless told otherwise, add the result to the statistics database."""
        from ..stats.db import StatsDB

        try:
            save_replay(race)
            if not stats:
                return
            with StatsDB() as db:
                db.add_race(race, mode, datetime.now())
        except (OSError, sqlite3.Error) as exc:
            self.notify(f"Race not recorded: {exc}", severity="error")
