"""Help pages."""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.widgets import Footer, Static

from .base import PitWallScreen, Sheet, TitleBar
from .palette import Palette

RACE_KEYS: list[tuple[str, str]] = [
    ("P then S/M/H/I/W", "Call the selected car in for soft, medium, hard, inter or wet tyres"),
    ("P then X", "Cancel the pit call"),
    ("E", "Engine mode: push / standard / conserve (push breaks engines)"),
    ("F", "Fuel mode: rich / normal / save"),
    ("U  D  N  T", "Orders: pUsh, Defend, Neutral, let Team-mate by"),
    ("TAB", "Switch between your two cars"),
    ("R", "Ask for a fresh weather radar picture (once a minute)"),
    ("V", "Cycle the main view: map, strategy predictor, weather, radio"),
    ("A", "Hand the selected car to an AI strategist, or take it back"),
    ("1 2 3 4", "Speed: 1x, 2x, 4x, 16x"),
    ("SPACE", "Pause"),
    ("END", "Simulate the rest of the race"),
    ("ESC", "Leave the race"),
]
HOTSEAT_KEYS = [
    ("Player 1", "Q car   W pick tyre   S box/cancel   E engine   D fuel   F orders"),
    ("Player 2", "U car   I pick tyre   K box/cancel   O engine   L fuel   P orders"),
    ("Shared", "SPACE pause   1-4 speed   TAB view   Z radar"),
]
REPLAY_KEYS = [
    ("← →", "Back or forward 30 seconds"),
    ("[ ]", "Previous or next lap"),
    ("< >", "Previous or next key event"),
    ("HOME END", "Start or finish"),
    ("SPACE 1-4 V", "Pause, speed and view, as in a live race"),
]
GUIDE = [
    ("Tyres", "Soft is fast and short-lived, hard is slow and patient. Around 80% wear the tyre falls off a cliff: "
     "lap times collapse. Below its temperature window a tyre slides and grains; above it, it wears faster."),
    ("Two compounds", "In a dry race every car must use two different dry compounds, or 30 seconds are added."),
    ("Undercut", "Stopping before the car ahead gives you fresh tyres while they are still on old ones."),
    ("Safety car", "The field slows down, so a stop costs about half as much. Under a VSC it costs about two thirds."),
    ("Rain", "Inters win from roughly 12% water, full wets from about 60%. Rain reaches the sectors one after another. "
     "The racing line dries first."),
    ("Fuel", "The tank holds just enough for a normal race. Pushing burns more; the +/- laps figure is your margin."),
    ("Predictor", "Simulates the rest of the race a few hundred times for each strategy and shows the average finish, "
     "the likely range, and the chance of points and a podium."),
    ("Track limits", "Three warnings are free. The next one is a five-second penalty, served at your next stop."),
]  # fmt: skip


def help_text(topic: str, p: Palette, width: int) -> Text:
    out = Text()

    def section(title: str, rows: list[tuple[str, str]], indent: int) -> None:
        out.append(f"{title}\n", style=f"bold {p.accent}")
        for key, text in rows:
            line, first = "", True
            for word in text.split():
                if len(line) + len(word) + 1 > width - indent - 1:
                    out.append((key if first else "").ljust(indent), style=f"bold {p.zone}")
                    out.append(line.strip() + "\n", style=p.fg)
                    line, first = "", False
                line += word + " "
            out.append((key if first else "").ljust(indent), style=f"bold {p.zone}")
            out.append(line.strip() + "\n", style=p.fg)
        out.append("\n")

    if topic == "race":
        section("ON THE PIT WALL", RACE_KEYS, 19)
        section("HOW TO WIN", GUIDE, 15)
        section("HOT SEAT", HOTSEAT_KEYS, 12)
        section("REPLAYS", REPLAY_KEYS, 14)
    return out


class HelpScreen(PitWallScreen):
    BINDINGS = [Binding("escape,q,question_mark,enter", "app.pop_screen", "Back")]

    def __init__(self, topic: str) -> None:
        super().__init__()
        self.topic = topic

    def compose(self) -> ComposeResult:
        yield TitleBar("HELP", "↑↓ to scroll")
        yield Sheet(lambda w: help_text(self.topic, self.palette, w), id="sheet")
        yield Static("")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#sheet").focus()
