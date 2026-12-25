"""The live race screen: also used for replays, the tutorial, challenges and hot-seat games."""

from __future__ import annotations

import time
from collections.abc import Callable

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widget import Widget

from ..session import RaceSession
from ..settings import SPEEDS
from ..sim.engine import Race
from ..sim.models import CommandKind, EventKind, Flag, Instruction
from ..sim.predictor import Forecast, predict, snapshot
from ..sim.tyres import ALL, Compound
from ..story import Commentary, Radio
from . import render
from .base import PitWallScreen
from .palette import Palette

VIEWS = ("map", "strategy", "weather", "radio")
COMPOUND_KEYS = {"s": Compound.SOFT, "m": Compound.MEDIUM, "h": Compound.HARD, "i": Compound.INTER, "w": Compound.WET}
ORDER_KEYS = {
    "u": Instruction.PUSH,
    "d": Instruction.DEFEND,
    "n": Instruction.NEUTRAL,
    "t": Instruction.LET_BY,
}
CYCLE_ENGINE = ("push", "standard", "conserve")
CYCLE_FUEL = ("rich", "normal", "save")
CYCLE_ORDER = ("neutral", "push", "defend", "let_by")
# hot-seat: action -> (player 1 key, player 2 key)
SPLIT_KEYS = {
    "q": (0, "car"), "w": (0, "compound"), "s": (0, "box"), "e": (0, "engine"), "d": (0, "fuel"), "f": (0, "order"),
    "u": (1, "car"), "i": (1, "compound"), "k": (1, "box"), "o": (1, "engine"), "l": (1, "fuel"), "p": (1, "order"),
}  # fmt: skip
BIG_NEWS = {EventKind.SAFETY_CAR, EventKind.VSC, EventKind.RED_FLAG, EventKind.RAIN, EventKind.TRACK_DRY}
OWN_NEWS = {EventKind.PUNCTURE, EventKind.DAMAGE, EventKind.CRASH, EventKind.FAILURE, EventKind.PENALTY}
FRAME = 1 / 12


class Pane(Widget):
    """A rectangle that draws itself with one of the functions in ``render``."""

    def __init__(self, draw: Callable[[int, int], Text], id: str) -> None:
        super().__init__(id=id)
        self.draw = draw

    def render(self) -> Text:
        width, height = self.size
        return self.draw(width, height) if width > 0 and height > 0 else Text("")


class RaceScreen(PitWallScreen):
    """Live race. All state that matters lives in ``session.race``."""

    HORIZONTAL_BREAKPOINTS = [(0, "-narrow"), (118, "-wide"), (160, "-huge")]
    VERTICAL_BREAKPOINTS = [(0, "-short"), (32, "-tall")]

    def __init__(self, session: RaceSession) -> None:
        super().__init__()
        self.session = session
        self.speed: int = 1
        self.paused = False
        self.view = "map"
        self.selected = [crew[0] if crew else 0 for crew in session.crews]
        self.choice = [Compound.MEDIUM, Compound.MEDIUM]  # hot-seat compound pickers
        self.turn = 0  # hot seat: whose car the shared panes follow
        self.pit_mode = False
        self.predicted = False  # the player has looked at the predictor (tutorial)
        self.forecasts: dict[int, list[Forecast]] = {}
        self.computing = False
        self.last_prediction = (-1, -99.0)  # car, race time
        self.leftover = 0.0
        self.clock = time.monotonic()
        self.flash = ""
        self.flash_until = 0.0
        self.closing = False
        self.seen = 0
        self.frame = 0
        self._new_feeds()

    @property
    def race(self) -> Race:
        return self.session.replay.race if self.session.replay else self.session.race

    @property
    def p(self) -> Palette:
        return self.pit_app.palette

    def _new_feeds(self) -> None:
        cars = [i for crew in self.session.crews for i in crew]
        self.radio = Radio(self.race, cars)
        self.commentary = Commentary(self.race)

    # -- layout -----------------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Pane(self._header, "head")
        with Horizontal(id="body"):
            yield Pane(self._tower, "tower")
            with Vertical(id="mid"):
                yield Pane(self._view, "view")
                yield Pane(self._coach, "coach")
                yield Pane(lambda w, h: self._driver(0, w, h), "driver0")
                yield Pane(lambda w, h: self._driver(1, w, h), "driver1")
                yield Pane(self._mini_radio, "mini")
            with Vertical(id="side"):
                yield Pane(self._predictor, "pred")
                yield Pane(lambda w, h: render.weather_panel(self.race, self.p, self.settings, w, h), "wx")
                yield Pane(lambda w, h: render.radio(self.radio.messages, self.p, w, h), "radio")
        yield Pane(lambda w, h: render.ticker(self.commentary.lines, self.p, w), "tick")
        yield Pane(self._keys, "keys")

    def on_mount(self) -> None:
        self.speed = self.session.speed or self.settings.speed
        self.clock = time.monotonic()
        if self.session.coach is None:
            self.query_one("#coach").display = False
        self.set_interval(FRAME, self._frame)
        self._request_prediction()

    # -- panes ------------------------------------------------------------------------------
    def _header(self, w: int, h: int) -> Text:
        note = self.flash if time.monotonic() < self.flash_until else self.session.note
        if self.session.replay:
            note = f"REPLAY {self.race.time / 60:.0f}/{self.session.replay.end / 60:.0f} min"
        return render.header(self.race, self.p, self.settings, w, self.speed, self.paused, note)

    def _focus(self) -> int | None:
        return self.selected[self.turn] if self.session.crews and self.session.crews[0] else None

    def _tower(self, w: int, h: int) -> Text:
        return render.tower(self.race, self.p, w, h, self.session.badges, self._focus())

    def _view(self, w: int, h: int) -> Text:
        if self.view == "strategy":
            return self._predictor(w, h)
        if self.view == "weather":
            return render.weather_panel(self.race, self.p, self.settings, w, h)
        if self.view == "radio":
            return render.radio(self.radio.messages, self.p, w, h)
        return render.track_map(self.race, self.race.track, self.p, w, h, self.session.badges)

    def _predictor(self, w: int, h: int) -> Text:
        car = self._focus()
        if car is None:
            return Text(" No car selected", style=self.p.dim)
        return render.predictor(
            self.forecasts.get(car, []), self.p, self.race.cars[car].entry.code, w, h, self.computing
        )

    def _panel_cars(self) -> list[int]:
        """The two cars shown in the driver panels."""
        if self.session.two_player:
            return list(self.selected)
        return self.session.crews[0][:2] if self.session.crews else []

    def _driver(self, slot: int, w: int, h: int) -> Text:
        cars = self._panel_cars()
        if slot >= len(cars):
            return Text("")
        index = cars[slot]
        plan = next((f.plan.describe() for f in self.forecasts.get(index, [])), "")
        tag = ""
        if self.session.two_player:
            tag = f"{self.session.names[slot]}, next {self.choice[slot].value}"
        return render.driver_panel(
            self.race,
            self.race.cars[index],
            self.session.badges[index],
            self.p,
            self.settings,
            w,
            h,
            self.session.two_player or index == self._focus(),
            plan,
            tag,
        )

    def _mini_radio(self, w: int, h: int) -> Text:
        return render.radio(self.radio.messages, self.p, w, h, title=False)

    def _coach(self, w: int, h: int) -> Text:
        coach = self.session.coach
        return render.notice(coach.text(self) if coach else "", self.p, w, h)

    def _keys(self, w: int, h: int) -> Text:
        p = self.p
        out = Text(style=f"{p.dim} on {p.bg}", no_wrap=True)

        def key(k: str, label: str) -> None:
            out.append(f" {k}", style=f"bold {p.accent}")
            out.append(f" {label}")

        if self.race.finished and not self.session.replay:
            key("ENTER", "race report")
        elif self.pit_mode:
            out.append(" BOX for", style=f"bold {p.fg}")
            for k, c in COMPOUND_KEYS.items():
                out.append(f" {k.upper()}", style=f"bold {p.tyre(c)}")
                out.append(f" {c.value}")
            key("X", "cancel call")
            key("ESC", "back")
        elif self.session.replay:
            key("←→", "30s")
            key("[ ]", "lap")
            key("< >", "event")
            key("SPC", "pause")
            key("1-4", "speed")
            key("V", "view")
            key("ESC", "leave")
        elif self.session.two_player:
            for name, start in (("P1", 0), ("P2", 6)):
                out.append(f" {name}", style=f"bold {p.fg}")
                for k, (_, action) in list(SPLIT_KEYS.items())[start : start + 6]:
                    key(k.upper(), {"compound": "tyre", "engine": "eng"}.get(action, action))
        else:
            key("P", "pit")
            key("E", "engine")
            key("F", "fuel")
            key("U/D/N/T", "orders")
            key("R", "radar")
            key("V", "view")
            key("TAB", "car")
            key("1-4", "speed")
            key("?", "help")
            if w > 100:
                key("A", "auto")
                key("SPC", "pause")
                key("END", "skip to finish")
                key("ESC", "menu")
        out.truncate(w)
        return out

    # -- time -------------------------------------------------------------------------------
    def _frame(self) -> None:
        now = time.monotonic()
        elapsed, self.clock = min(now - self.clock, 0.25), now
        if self.app.screen is not self:
            return  # something is on top of us (help, dialogs): time stands still
        self.advance(elapsed)
        self.frame += 1
        self.refresh_panes(everything=self.frame % 4 == 0)

    def advance(self, real_seconds: float) -> None:
        """Move the race forward by some wall-clock time at the current speed."""
        race = self.race
        if not self.paused and not race.finished:
            self.leftover += real_seconds * self.speed / race.config.dt
            ticks = int(self.leftover)
            self.leftover -= ticks
            if self.session.replay:
                race.run_until(race.time + ticks * race.config.dt)
            else:
                race.tick(ticks)
        self._digest()

    def _digest(self) -> None:
        race = self.race
        self.radio.update(race)
        self.commentary.update(race)
        cars = {i for crew in self.session.crews for i in crew}
        while self.seen < len(race.events) and race.events[self.seen].time <= race.time:
            e = race.events[self.seen]
            self.seen += 1
            big = e.kind in BIG_NEWS or (e.kind in OWN_NEWS and e.car in cars)
            if big and self.settings.slow_on_events and self.speed > 1 and not self.session.replay:
                self.speed = 1
                self.say(f"{e.kind.value.replace('_', ' ').upper()}: speed set to 1x")
            if big:
                self.last_prediction = (-1, -99.0)
        self._request_prediction()

    def refresh_panes(self, everything: bool = True) -> None:
        """The map animates every frame; text panes refresh a few times a second."""
        if everything:
            for pane in self.query(Pane):
                pane.refresh()
        elif self.view == "map":
            self.query_one("#view", Pane).refresh()

    def say(self, text: str, seconds: float = 4.0) -> None:
        self.flash, self.flash_until = text, time.monotonic() + seconds

    # -- predictor ---------------------------------------------------------------------------
    def _request_prediction(self) -> None:
        """Start a background Monte Carlo when the last one is stale."""
        car = self._focus()
        race = self.race
        if car is None or self.computing or race.finished or not race.cars[car].active or not self.is_mounted:
            return
        last_car, last_time = self.last_prediction
        if car == last_car and race.time - last_time < 20.0 * max(1, self.speed / 2):
            return
        self.last_prediction = (car, race.time)
        self.computing = True
        snap = snapshot(race, self.session.tyre_bias)

        def work() -> None:
            result = predict(snap, car)
            if self.is_mounted:
                self.app.call_from_thread(self._prediction_ready, car, result)

        self.run_worker(work, thread=True, group="predictor", exit_on_error=False)

    def _prediction_ready(self, car: int, result: list[Forecast]) -> None:
        self.computing = False
        if result:
            self.forecasts[car] = result

    # -- input ------------------------------------------------------------------------------
    def on_key(self, event: events.Key) -> None:
        event.stop()
        event.prevent_default()
        self.press(event.key, event.character or "")
        self.refresh_panes()

    def press(self, key: str, character: str = "") -> None:
        """Handle one key. Split from ``on_key`` so tests can call it directly."""
        k = key.lower()
        if self.pit_mode:
            self._pit_key(k)
        elif self.race.finished and not self.session.replay and k in ("enter", "escape", "space"):
            self.leave()
        elif k == "space":
            self.paused = not self.paused
        elif k in ("1", "2", "3", "4"):
            self.speed = SPEEDS[int(k) - 1]
            self.paused = False
        elif k == "escape":
            self._ask_to_leave()
        elif character == "?" or k == "f1":
            self.pit_app.show_help("race")
        elif (k == "v" and not self.session.two_player) or (k == "tab" and self.session.two_player):
            self.view = VIEWS[(VIEWS.index(self.view) + 1) % len(VIEWS)]
            self.predicted |= self.view == "strategy"
        elif self.session.replay:
            self._replay_key(k)
        elif k == "end":
            self.skip_to_finish()
        elif k in ("r", "z"):
            car = self._focus()
            if car is not None and not self.race.command(car, CommandKind.FORECAST):
                self.say("Radar refreshes once a minute")
        elif self.session.two_player:
            if k in SPLIT_KEYS:
                self._split_action(*SPLIT_KEYS[k])
        else:
            self._solo_key(k)

    def _solo_key(self, k: str) -> None:
        crew = self.session.crews[0] if self.session.crews else []
        if not crew:
            return
        car = self.selected[0]
        if k == "tab":
            self.selected[0] = crew[(crew.index(car) + 1) % len(crew)]
            self._request_prediction()
        elif k == "p":
            self.pit_mode = True
        elif k == "e":
            self._cycle(car, CommandKind.ENGINE, CYCLE_ENGINE, self.race.cars[car].engine.value)
        elif k == "f":
            self._cycle(car, CommandKind.FUEL, CYCLE_FUEL, self.race.cars[car].fuel_mode.value)
        elif k in ORDER_KEYS:
            self._send(car, CommandKind.INSTRUCT, ORDER_KEYS[k].value)
        elif k == "a":
            self._send(car, CommandKind.AUTO, "off" if car in self.race.auto else "on")

    def _pit_key(self, k: str) -> None:
        self.pit_mode = False
        car = self.selected[0]
        if k in COMPOUND_KEYS:
            self._send(car, CommandKind.PIT, COMPOUND_KEYS[k].value)
        elif k == "x":
            self._send(car, CommandKind.CANCEL_PIT)

    def _split_action(self, player: int, action: str) -> None:
        self.turn = player
        crew = self.session.crews[player]
        car = self.selected[player]
        state = self.race.cars[car]
        if action == "car":
            self.selected[player] = crew[(crew.index(car) + 1) % len(crew)]
        elif action == "compound":
            self.choice[player] = ALL[(ALL.index(self.choice[player]) + 1) % len(ALL)]
        elif action == "box":
            if state.pit_request is not None:
                self._send(car, CommandKind.CANCEL_PIT)
            else:
                self._send(car, CommandKind.PIT, self.choice[player].value)
        elif action == "engine":
            self._cycle(car, CommandKind.ENGINE, CYCLE_ENGINE, state.engine.value)
        elif action == "fuel":
            self._cycle(car, CommandKind.FUEL, CYCLE_FUEL, state.fuel_mode.value)
        else:
            self._cycle(car, CommandKind.INSTRUCT, CYCLE_ORDER, state.instruction.value)

    def _cycle(self, car: int, kind: CommandKind, options: tuple[str, ...], current: str) -> None:
        self._send(car, kind, options[(options.index(current) + 1) % len(options)])

    def _send(self, car: int, kind: CommandKind, value: str = "") -> None:
        code = self.race.cars[car].entry.code
        if self.race.command(car, kind, value):
            what = f"{kind.value.replace('_', ' ')} {value.replace('_', ' ')}".strip()
            self.say(f"{code}: {what}")
        else:
            self.say(f"{code}: not possible now")

    def _replay_key(self, k: str) -> None:
        player = self.session.replay
        assert player is not None
        now = player.race.time
        lap = player.race.leader_lap + 1
        if k == "right":
            player.seek(now + 30)
        elif k == "left":
            player.seek(now - 30)
        elif k in ("]", "right_square_bracket"):
            player.seek_lap(lap + 1)
        elif k in ("[", "left_square_bracket"):
            player.seek_lap(lap - 1)
        elif k == "home":
            player.seek(0)
        elif k == "end":
            player.seek(player.end)
        elif k in ("full_stop", ".", ">", "greater_than_sign"):
            e = player.next_event(now)
            player.seek(e.time - 3 if e else player.end)
        elif k in ("comma", ",", "<", "less_than_sign"):
            e = player.previous_event(now)
            player.seek(e.time - 3 if e else 0)
        elif k == "enter" and player.race.finished:
            self.leave()
            return
        else:
            return
        self._new_feeds()
        self.seen = len(player.race.events)
        self._digest()

    # -- leaving -----------------------------------------------------------------------------
    def skip_to_finish(self) -> None:
        """Hand every car to the AI strategist and simulate to the flag."""
        race = self.race
        for crew in self.session.crews:
            for car in crew:
                if car not in race.auto:
                    race.command(car, CommandKind.AUTO, "on")
        race.run()
        self._digest()

    def _ask_to_leave(self) -> None:
        if self.session.replay:
            self.leave()
            return
        text = "Leave this race? It will not count, and it cannot be resumed."
        self.pit_app.confirm(text, lambda: self.app.pop_screen())

    def leave(self) -> None:
        if self.closing:
            return
        self.closing = True
        self.app.pop_screen()
        if self.session.on_done and self.race.finished:
            self.session.on_done(self.race)

    @property
    def flag(self) -> Flag:
        return self.race.flag


__all__ = ["Pane", "RaceScreen"]
