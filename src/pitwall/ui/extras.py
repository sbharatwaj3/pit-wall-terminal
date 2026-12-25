"""Challenges, tutorial, hot seat, replays, statistics, circuits and settings."""

from __future__ import annotations

import random
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, OptionList, Static
from textual.widgets.option_list import Option

from ..challenges import Challenge, ChallengeCoach, challenge_config, judge, load_challenges, load_medals, store_medal
from ..replay import ReplayError, ReplayPlayer, list_replays, load_replay
from ..session import RaceSession
from ..settings import SPEEDS, write_atomic
from ..sim.engine import Race
from ..sim.loader import build_track, builtin_grid, track_specs, user_dir
from ..sim.models import fmt_time
from ..sim.track import Track
from ..sim.trackgen import STYLES, GenerationError, generate_track, to_toml
from ..stats.db import StatsDB
from ..tutorial import TutorialCoach, tutorial_config
from .base import Choice, Form, PitWallScreen, Sheet, TitleBar
from .menus import LENGTHS, WEATHER, RaceSetup, difficulty_choice, launch, quick_config, team_choice, track_choice
from .menus import track_facts as facts_text
from .palette import PALETTES, Palette
from .race import Pane
from .render import fit, track_map

MEDAL_MARK = {"gold": "★ gold", "silver": "☆ silver", "bronze": "• bronze"}


def heading(text: str, p: Palette, width: int) -> Text:
    return Text().append(fit(f" {text}", width) + "\n", style=f"bold {p.fg} on {p.panel}")


# -- challenges and tutorial ----------------------------------------------------------------------


class ChallengeMenu(PitWallScreen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        yield TitleBar("CHALLENGES", "ENTER to start")
        yield OptionList(id="items")
        yield Static("", id="detail")
        yield Footer()

    def on_mount(self) -> None:
        self.reload()

    def on_screen_resume(self) -> None:
        self.reload()

    def reload(self) -> None:
        medals = load_medals()
        menu = self.query_one("#items", OptionList)
        keep = menu.highlighted or 0
        menu.clear_options()
        for n, c in enumerate(load_challenges(), 1):
            mark = MEDAL_MARK.get(medals.get(c.id, ""), "")
            menu.add_option(Option(f"{n:>2}  {c.title:<26}{track_specs()[c.track].name:<30}{mark}", id=c.id))
        menu.highlighted = keep
        menu.focus()

    def _get(self, key: str) -> Challenge:
        return next(c for c in load_challenges() if c.id == key)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        p, c = self.palette, self._get(str(event.option.id))
        text = Text(style=p.fg)
        text.append(f"{c.brief}\n")
        text.append(f"{c.objective()}\n", style=p.accent)
        text.append(f"{builtin_grid().team(c.team).name}, {c.laps} laps", style=p.dim)
        self.query_one("#detail", Static).update(text)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        challenge = self._get(str(event.option.id))
        config = challenge_config(challenge)
        app = self.pit_app
        session = RaceSession.from_config(config)
        session.coach = ChallengeCoach(challenge)

        def done(race: Race) -> None:
            app.record_race(race, "challenge")
            medal, place = judge(challenge, race)
            if medal:
                try:
                    store_medal(challenge.id, medal)
                except OSError as exc:
                    self.notify(f"Medal not saved: {exc}", severity="error")
                app.notify(f"P{place}: {medal.upper()} medal!", title=challenge.title, timeout=10)
            else:
                where = f"P{place}" if place < 99 else "Did not finish"
                app.notify(f"{where}: no medal this time. {challenge.hint}", title=challenge.title, timeout=12)
            app.show_report(race, config.controlled)

        session.on_done = done
        app.start_race(session)


def start_tutorial(screen: PitWallScreen) -> None:
    config = tutorial_config()
    launch(screen, config, [config.controlled], "tutorial", coach=TutorialCoach(), speed=1)


# -- hot seat ---------------------------------------------------------------------------------------


class HotSeat(RaceSetup):
    heading = "HOT SEAT"

    def choices(self) -> list[Choice]:
        return [
            team_choice("Player 1", 4, "team"),
            team_choice("Player 2", 5, "team2"),
            track_choice(),
            Choice("length", "Distance", list(LENGTHS), 1, "Share of the full race distance."),
            Choice("weather", "Weather", list(WEATHER), hint="Player 1 uses Q W S E D F, player 2 uses U I K O L P."),
            difficulty_choice(self.settings.difficulty),
        ]

    def on_form_submitted(self, event: Form.Submitted) -> None:
        values = self.form.values()
        if values["team"] == values["team2"]:
            self.notify("Pick two different teams.", severity="warning")
            return
        config, crews = quick_config({**values, "title": "Hot seat"}, [values["team"], values["team2"]])
        launch(self, config, crews, "hotseat")


# -- replays ----------------------------------------------------------------------------------------


class ReplayMenu(PitWallScreen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back"), Binding("d", "delete", "Delete")]

    def compose(self) -> ComposeResult:
        yield TitleBar("REPLAYS", "ENTER to watch")
        yield OptionList(id="items")
        yield Footer()

    def on_mount(self) -> None:
        self.reload()

    def reload(self) -> None:
        self.replays = list_replays()
        menu = self.query_one("#items", OptionList)
        menu.clear_options()
        for i, r in enumerate(self.replays):
            when = r.saved.replace("T", " ")[:16]
            menu.add_option(Option(Text(f"{when}  {r.track:<28}{r.laps:>3} laps  won by {r.winner}"), id=str(i)))
        if not self.replays:
            menu.add_option(Option("No replays yet: every race you finish lands here.", disabled=True))
        else:
            menu.highlighted = 0
        menu.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        info = self.replays[int(str(event.option.id))]
        try:
            config, decisions, fingerprint = load_replay(info.path)
        except ReplayError as exc:
            self.notify(str(exc), severity="error")
            return
        player = ReplayPlayer(config, decisions, fingerprint)
        if not player.matches:
            self.notify(
                "This race was recorded by a different version and may play out differently.", severity="warning"
            )
        crews = [list(config.controlled)] if config.controlled else [[0, 1]]
        session = RaceSession(player.race, crews, replay=player)
        session.on_done = lambda race: self.pit_app.show_report(race, config.controlled)
        self.pit_app.start_race(session)

    def action_delete(self) -> None:
        menu = self.query_one("#items", OptionList)
        if not self.replays or menu.highlighted is None:
            return
        info = self.replays[menu.highlighted]

        def remove() -> None:
            info.path.unlink(missing_ok=True)
            self.reload()

        self.pit_app.confirm(f"Delete the replay of {info.track} from {info.saved[:10]}?", remove)


# -- statistics --------------------------------------------------------------------------------------


class Statistics(PitWallScreen):
    BINDINGS = [
        Binding("left", "page(-1)", "◀ ▶ page"),
        Binding("right,tab", "page(1)", "Next", show=False),
        Binding("a", "pick(0)", "Head-to-head: driver A"),
        Binding("b", "pick(1)", "driver B"),
        Binding("escape,q", "app.pop_screen", "Back"),
    ]
    PAGES = ("Drivers", "Teams", "Circuits", "Head to head", "Recent")

    def __init__(self) -> None:
        super().__init__()
        self.page = 0
        self.pair = [0, 1]
        self.db: StatsDB | None = None
        self.error = ""

    def compose(self) -> ComposeResult:
        yield TitleBar("STATISTICS")
        yield Static("", id="page-tabs")
        yield Sheet(self._draw, id="sheet")
        yield Footer()

    def on_mount(self) -> None:
        try:
            self.db = StatsDB()
        except OSError as exc:
            self.error = str(exc)
        self._show()
        self.query_one("#sheet").focus()

    def on_unmount(self) -> None:
        if self.db:
            self.db.conn.close()

    def _show(self) -> None:
        p = self.palette
        text = Text(no_wrap=True)
        for i, name in enumerate(self.PAGES):
            text.append(f" {name} ", style=f"bold {p.bg} on {p.accent}" if i == self.page else p.dim)
            text.append(" ")
        self.query_one("#page-tabs", Static).update(text)
        self.query_one("#sheet", Sheet).show(self._draw)

    def action_page(self, step: int) -> None:
        self.page = (self.page + step) % len(self.PAGES)
        self._show()

    def action_pick(self, side: int) -> None:
        if self.db and (people := self.db.drivers()):
            self.pair[side] = (self.pair[side] + 1) % len(people)
            self.page = 3
            self._show()

    def _draw(self, width: int) -> Text:
        p = self.palette
        if self.db is None:
            return Text(self.error, style=p.bad)
        if not self.db.race_count():
            return Text("No races yet. Finish one and the numbers appear here.", style=p.dim)
        return (self._drivers, self._teams, self._tracks, self._versus, self._recent)[self.page](self.db, width)

    def _drivers(self, db: StatsDB, width: int) -> Text:
        p = self.palette
        out = heading(f"{'DRIVER':<22}RACES WINS POD POLE   PTS BEST  AVG OUT", p, width)
        for r in db.driver_records():
            out.append(f" {r.driver:<22}", style=f"bold {p.fg}")
            out.append(f"{r.races:>5}{r.wins:>5}{r.podiums:>4}{r.poles:>5}{r.points:>6.0f}", style=p.fg)
            out.append(f"  P{r.best:<3}{r.average:>4.1f}{r.retirements:>4}\n", style=p.dim)
        return out

    def _teams(self, db: StatsDB, width: int) -> Text:
        p = self.palette
        out = heading(f"{'TEAM':<26}ENTRIES  WINS  POINTS", p, width)
        for team, entries, wins, points in db.team_records():
            out.append(f" {team:<26}", style=f"bold {p.fg}")
            out.append(f"{entries:>7}{wins:>6}{points:>8.0f}\n", style=p.fg)
        return out

    def _tracks(self, db: StatsDB, width: int) -> Text:
        p = self.palette
        out = heading(f"{'CIRCUIT':<28}RACES  LAP RECORD", p, width)
        for r in db.track_records():
            out.append(f" {fit(r.track, 28)}", style=f"bold {p.fg}")
            out.append(f"{r.races:>5}  ", style=p.fg)
            out.append(fmt_time(r.lap_time), style=f"bold {p.best}")
            out.append(f" {r.lap_driver}\n", style=p.fg)
            out.append(f"   most wins: {r.most_wins} ({r.wins})\n", style=p.dim)
        return out

    def _versus(self, db: StatsDB, width: int) -> Text:
        p = self.palette
        people = db.drivers()
        a, b = (people[i % len(people)] for i in self.pair)
        out = heading("HEAD TO HEAD   A and B change the drivers", p, width)
        out.append(f"\n {a[1]:>24}", style=f"bold {p.accent}")
        out.append("  v  ", style=p.dim)
        out.append(f"{b[1]}\n\n", style=f"bold {p.zone}")
        h = db.head_to_head(a[0], b[0])
        for label, x, y in (
            ("finished ahead", h.ahead_a, h.ahead_b),
            ("started ahead", h.quali_a, h.quali_b),
            ("points", h.points_a, h.points_b),
        ):
            total = max(x + y, 1)
            left = int(16 * x / total)
            right = int(16 * y / total)
            out.append(f"{x:>7.0f} ", style=p.accent)
            out.append(" " * (16 - left) + "█" * left, style=p.accent)
            out.append("│", style=p.dim)
            out.append("█" * right + " " * (16 - right), style=p.zone)
            out.append(f" {y:<6.0f}", style=p.zone)
            out.append(f"{label}\n", style=p.dim)
        out.append(f"\n Races together: {h.races}", style=p.dim)
        return out

    def _recent(self, db: StatsDB, width: int) -> Text:
        p = self.palette
        out = heading("RECENT RACES", p, width)
        for when, mode, track, winner in db.recent(40):
            out.append(f" {when.replace('T', ' ')[:16]}  ", style=p.dim)
            out.append(f"{mode:<10}{fit(track, 27)} {winner}\n", style=p.fg)
        return out


# -- circuits ----------------------------------------------------------------------------------------


class Circuits(PitWallScreen):
    BINDINGS = [
        Binding("g", "generate", "Generate new"),
        Binding("t", "style", "Style"),
        Binding("s", "save", "Save generated"),
        Binding("escape", "app.pop_screen", "Back"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.track: Track = build_track(next(iter(track_specs().values())))
        self.generated: Track | None = None
        self.style: str | None = None

    def compose(self) -> ComposeResult:
        yield TitleBar("CIRCUITS", "G to generate")
        with Horizontal(classes="row"):
            yield OptionList(id="circuit-list")
            with Vertical():
                yield Pane(lambda w, h: track_map(None, self.track, self.palette, w, h, {}), "side-map")
                yield Static("", id="facts")
        yield Footer()

    def on_mount(self) -> None:
        self.reload()

    def reload(self, select: str | None = None) -> None:
        menu = self.query_one("#circuit-list", OptionList)
        menu.clear_options()
        specs = list(track_specs().values())
        for s in specs:
            menu.add_option(Option(s.name, id=s.id))
        menu.highlighted = next((i for i, s in enumerate(specs) if s.id == select), 0)
        menu.focus()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self.show(build_track(track_specs()[str(event.option.id)]))

    def show(self, track: Track, note: str = "") -> None:
        self.track = track
        text = facts_text(track, self)
        if note:
            text.append(f"\n{note}", style=self.palette.warn)
        self.query_one("#facts", Static).update(text)
        self.query_one("#side-map").refresh()

    def action_style(self) -> None:
        options: list[str | None] = [None, *STYLES]
        self.style = options[(options.index(self.style) + 1) % len(options)]
        self.notify(f"Generator style: {self.style or 'any'}")

    def action_generate(self) -> None:
        try:
            self.generated = generate_track(random.randrange(10**6), self.style)
        except GenerationError as exc:
            self.notify(str(exc), severity="warning")
            return
        self.show(self.generated, "Not saved: press S to keep it, G for another.")

    def action_save(self) -> None:
        if self.generated is None:
            self.notify("Generate a circuit first (G).")
            return
        spec = self.generated.spec
        try:
            write_atomic(user_dir() / "tracks" / f"{spec.id}.toml", to_toml(spec))
        except OSError as exc:
            self.notify(f"Not saved: {exc}", severity="error")
            return
        self.notify(f"{spec.name} saved. You can race there now.")
        self.generated = None
        self.reload(spec.id)


# -- settings ----------------------------------------------------------------------------------------


class SettingsScreen(PitWallScreen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        s = self.settings
        themes: list[tuple[Any, str]] = [(p.name, p.title) for p in PALETTES.values()]
        onoff: list[tuple[Any, str]] = [(False, "Off"), (True, "On")]
        rows = [
            Choice("theme", "Theme", themes, hint="Colours for the whole game.").select(s.theme),
            Choice(
                "accessible", "Accessibility", list(onoff),
                hint="High contrast, and symbols or letters wherever colour carries meaning. Overrides the theme.",
            ).select(s.accessible),
            Choice("units", "Units", [("metric", "Metric"), ("imperial", "Imperial")]).select(s.units),
            Choice("speed", "Race speed", [(x, f"{x}x") for x in SPEEDS], hint="Speed at the start of a race.").select(
                s.speed
            ),
            Choice(
                "slow_on_events", "Slow for news", list(onoff),
                hint="Drop to 1x for safety cars, rain and trouble with your cars.",
            ).select(s.slow_on_events),
            difficulty_choice(s.difficulty),
            Choice(
                "race_length", "Career races", [(n, f"{n}% distance") for n in (25, 50, 75, 100)],
                hint="Length of races in career mode.",
            ).select(s.race_length),
        ]  # fmt: skip
        yield TitleBar("SETTINGS", "saved as you go")
        yield Form(rows, id="form")
        yield Pane(self._sample, "sample")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#form").focus()

    def on_form_changed(self, event: Form.Changed) -> None:
        setattr(self.settings, event.choice.key, event.choice.value)
        self.pit_app.store_settings()
        self.refresh(recompose=False)
        for widget in self.query("*"):
            widget.refresh()

    def _sample(self, w: int, h: int) -> Text:
        p = self.palette
        out = Text(" Sample: ", style=p.dim)
        for label, color in (("good", p.good), ("careful", p.warn), ("bad", p.bad), ("fastest", p.best)):
            out.append(f" {label} ", style=f"bold {color}")
        out.append("\n Tyres:  ", style=p.dim)
        for letter, color in (("S", p.soft), ("M", p.medium), ("H", p.hard), ("I", p.inter), ("W", p.wet)):
            out.append(f" {letter} ", style=f"bold {p.bg} on {color}")
            out.append(" ")
        return out


__all__ = ["ChallengeMenu", "Circuits", "HotSeat", "ReplayMenu", "SettingsScreen", "Statistics"]
