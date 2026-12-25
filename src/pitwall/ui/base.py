"""Shared building blocks for every screen."""

from __future__ import annotations

import textwrap
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen, Screen
from textual.widget import Widget
from textual.widgets import Footer, Static

from ..settings import Settings
from .palette import Palette

if TYPE_CHECKING:
    from .app import PitWallApp


class PitWallScreen(Screen[None]):
    """Screen with typed access to the app's palette and settings."""

    @property
    def pit_app(self) -> PitWallApp:
        return cast("PitWallApp", self.app)

    @property
    def settings(self) -> Settings:
        return self.pit_app.settings

    @property
    def palette(self) -> Palette:
        return self.pit_app.palette


class TitleBar(Static):
    """One-line banner at the top of menu screens."""

    def __init__(self, title: str, right: str = "") -> None:
        super().__init__(id="title")
        self.title = title
        self.right = right

    def render(self) -> Text:
        p = cast("PitWallApp", self.app).palette
        text = Text(style=f"{p.fg} on {p.panel}", no_wrap=True)
        text.append(" PIT WALL ", style=f"bold {p.bg} on {p.accent}")
        text.append(f"  {self.title}", style="bold")
        room = self.size.width - text.cell_len - len(self.right) - 1
        text.append(" " * max(1, room))
        text.append(self.right + " ", style=p.dim)
        return text


@dataclass
class Choice:
    """A form row: a label with a set of values to flick through."""

    key: str
    label: str
    options: list[tuple[Any, str]]
    index: int = 0
    hint: str = ""

    @property
    def value(self) -> Any:
        return self.options[self.index][0]

    @property
    def text(self) -> str:
        return self.options[self.index][1]

    def select(self, value: Any) -> Choice:
        for i, (v, _) in enumerate(self.options):
            if v == value:
                self.index = i
        return self


class Form(Widget, can_focus=True):
    """Up/down picks a row, left/right changes it, Enter submits."""

    BINDINGS = [
        Binding("up", "move(-1)", "Up", show=False),
        Binding("down", "move(1)", "Down", show=False),
        Binding("left", "change(-1)", "◀ ▶ change"),
        Binding("right", "change(1)", "Change", show=False),
        Binding("enter", "submit", "Confirm"),
    ]

    class Changed(Message):
        def __init__(self, form: Form, choice: Choice) -> None:
            super().__init__()
            self.form, self.choice = form, choice

    class Submitted(Message):
        def __init__(self, form: Form) -> None:
            super().__init__()
            self.form = form

    def __init__(self, choices: list[Choice], id: str | None = None, label_width: int = 18) -> None:
        super().__init__(id=id)
        self.choices = choices
        self.row = 0
        self.label_width = label_width

    def get_content_height(self, container: Any, viewport: Any, width: int) -> int:
        return len(self.choices) + 4

    def values(self) -> dict[str, Any]:
        return {c.key: c.value for c in self.choices}

    def __getitem__(self, key: str) -> Choice:
        return next(c for c in self.choices if c.key == key)

    def set_choices(self, choices: list[Choice]) -> None:
        self.choices = choices
        self.row = min(self.row, max(0, len(choices) - 1))
        self.refresh(layout=True)

    def action_move(self, step: int) -> None:
        if self.choices:
            self.row = (self.row + step) % len(self.choices)
            self.refresh()

    def action_change(self, step: int) -> None:
        if self.choices:
            choice = self.choices[self.row]
            choice.index = (choice.index + step) % len(choice.options)
            self.refresh()
            self.post_message(self.Changed(self, choice))

    def action_submit(self) -> None:
        self.post_message(self.Submitted(self))

    def on_click(self, event: events.Click) -> None:
        if 0 <= event.y < len(self.choices):
            if event.y == self.row:
                self.action_change(-1 if event.x <= self.label_width + 4 else 1)
            self.row = event.y
            self.refresh()

    def render(self) -> Text:
        p = cast("PitWallApp", self.app).palette
        out = Text(no_wrap=True)
        for i, c in enumerate(self.choices):
            on = i == self.row and self.has_focus
            row = Text(style=f"{p.fg} on {p.select}" if on else p.fg)
            row.append("► " if on else "  ", style=p.accent)
            row.append(c.label.ljust(self.label_width), style="bold" if on else p.dim)
            row.append("◀ " if on else "  ", style=p.accent)
            row.append(c.text, style="bold")
            row.append(" ▶" if on else "", style=p.accent)
            row.truncate(self.size.width, overflow="ellipsis")
            row.append(" " * max(0, self.size.width - row.cell_len))
            out.append_text(row)
            out.append("\n")
        hint = self.choices[self.row].hint if self.choices else ""
        out.append("\n" + textwrap.fill(hint, max(10, self.size.width - 1)), style=p.dim)
        return out


class Sheet(VerticalScroll):
    """Scrollable page of Rich text produced by a draw function of the available width."""

    def __init__(self, draw: Callable[[int], Text], id: str | None = None, classes: str | None = None) -> None:
        super().__init__(id=id, classes=classes)
        self.draw = draw
        self._body = Static()

    def compose(self) -> ComposeResult:
        yield self._body

    def on_mount(self) -> None:
        self.redraw()

    def on_resize(self) -> None:
        self.redraw()

    def redraw(self) -> None:
        width = max(20, self.size.width - 2)
        self._body.update(self.draw(width))

    def show(self, draw: Callable[[int], Text]) -> None:
        self.draw = draw
        self.redraw()
        self.scroll_home(animate=False)


class Confirm(ModalScreen[bool]):
    """Yes/no dialog."""

    BINDINGS = [
        Binding("y,enter", "answer(True)", "Yes"),
        Binding("n,escape", "answer(False)", "No"),
    ]

    def __init__(self, text: str) -> None:
        super().__init__()
        self.text = text

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            yield Static(self.text, id="dialog-text")
            yield Static("[b]Y[/b] yes    [b]N[/b] no", id="dialog-keys")

    def action_answer(self, value: bool) -> None:
        self.dismiss(value)


class TextPage(PitWallScreen):
    """Title, one scrolling sheet, footer. Good enough for most read-only screens."""

    BINDINGS = [Binding("escape,q", "app.pop_screen", "Back")]

    def __init__(self, title: str, draw: Callable[[int], Text]) -> None:
        super().__init__()
        self.page_title = title
        self.draw = draw

    def compose(self) -> ComposeResult:
        yield TitleBar(self.page_title)
        yield Sheet(self.draw, id="sheet")
        yield Footer()
