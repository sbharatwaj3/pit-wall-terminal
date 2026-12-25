"""Main menu, quick race, report and the smaller menu screens."""

from __future__ import annotations

import random
from collections.abc import Callable

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, OptionList, Static
from textual.widgets.option_list import Option

from ..session import RaceSession
from ..settings import DIFFICULTIES
from ..sim.engine import Race
from ..sim.loader import build_track, load_grid, track_specs
from ..sim.models import RaceConfig, default_entries
from ..sim.track import Track
from . import render
from .base import Choice, Form, PitWallScreen, Sheet, TitleBar
from .race import Pane
from .report import PAGES

LOGO = """\
█▀█ █ ▀█▀  █ █ █ ▄▀█ █   █
█▀▀ █  █   ▀▄▀▄▀ █▀█ █▄▄ █▄▄
Meridian Open Series"""

MENU: list[tuple[str, str, str]] = [
    ("season", "Season Sim (F1)", "Real grids and circuits: replay any season since 2011 or project the next one."),
    ("quick", "Quick Race", "Pick a circuit, a team and the weather, then go racing."),
    ("career", "Career", "Run a team through 12-race seasons: money, upgrades, drivers, glory."),
    ("challenge", "Challenges", "Ten awkward situations. Find the way out from the pit wall."),
    ("tutorial", "Tutorial", "A short race that teaches every control, one step at a time."),
    ("hotseat", "Hot Seat", "Two strategists, one keyboard, two teams."),
    ("replays", "Replays", "Watch any finished race again and scrub to the good bits."),
    ("stats", "Statistics", "All-time records, head-to-heads and track records."),
    ("tracks", "Circuits", "Browse the calendar, or generate a brand new circuit."),
    ("settings", "Settings", "Themes, units, speed, difficulty, accessibility."),
    ("help", "Help", "Controls and a short guide to strategy."),
    ("quit", "Quit", "Back to the real world."),
]


class MainMenu(PitWallScreen):
    BINDINGS = [Binding("q", "app.quit", "Quit")]

    def __init__(self) -> None:
        super().__init__()
        self.demo = self._new_demo()

    def _new_demo(self) -> Race:
        spec = random.choice(list(track_specs(include_user=False).values()))
        race = Race(
            RaceConfig(track=spec, entries=default_entries(load_grid()), seed=random.randrange(10**6), laps=spec.laps)
        )
        race.run_until(random.uniform(100, 3000))
        return race

    def compose(self) -> ComposeResult:
        with Horizontal():
            with Vertical(id="menu-left"):
                yield Static(LOGO, id="logo")
                yield OptionList(*[Option(label, id=key) for key, label, _ in MENU], id="menu")
            with Vertical(id="menu-right"):
                yield Pane(self._attract, "attract")
                yield Static("", id="blurb")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#menu").focus()
        self.set_interval(1 / 8, self._tick)

    def _tick(self) -> None:
        if self.app.screen is self:
            if self.demo.finished:
                self.demo = self._new_demo()
            self.demo.tick(2)
            self.query_one("#attract").refresh()

    def _attract(self, w: int, h: int) -> Text:
        p = self.palette
        text = Text(render.fit(f" {self.demo.track.name}", w), style=f"bold {p.dim}")
        text.append("\n")
        text.append_text(render.track_map(self.demo, self.demo.track, p, w, h - 1, {}))
        return text

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        blurb = next((text for key, _, text in MENU if key == event.option.id), "")
        self.query_one("#blurb", Static).update(blurb)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.open(str(event.option.id))

    def open(self, key: str) -> None:
        app = self.pit_app
        if key == "quit":
            app.exit()
        elif key == "help":
            app.show_help("race")
        elif key == "quick":
            app.push_screen(QuickRace())
        elif key == "season":
            from .season import SeasonMenu

            app.push_screen(SeasonMenu())
        elif key == "career":
            from .career import CareerMenu

            app.push_screen(CareerMenu())
        else:
            from . import extras

            if key == "tutorial":
                extras.start_tutorial(self)
            else:
                screens = {
                    "challenge": extras.ChallengeMenu,
                    "hotseat": extras.HotSeat,
                    "replays": extras.ReplayMenu,
                    "stats": extras.Statistics,
                    "tracks": extras.Circuits,
                    "settings": extras.SettingsScreen,
                }
                app.push_screen(screens[key]())


class RaceSetup(PitWallScreen):
    """A form on the left, the chosen circuit on the right."""

    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]
    heading = "RACE SETUP"

    def choices(self) -> list[Choice]:
        raise NotImplementedError

    def compose(self) -> ComposeResult:
        yield TitleBar(self.heading, "ENTER to start")
        with Horizontal(classes="row"):
            with Vertical(classes="half"):
                yield Form(self.choices(), id="form", label_width=11)
            with Vertical(classes="half"):
                yield Pane(self._map, "side-map")
                yield Static("", id="facts")
        yield Footer()

    @property
    def form(self) -> Form:
        return self.query_one("#form", Form)

    def on_mount(self) -> None:
        self.form.focus()
        self._describe()

    def track(self) -> Track:
        return build_track(track_specs()[self.form["track"].value])

    def _map(self, w: int, h: int) -> Text:
        return render.track_map(None, self.track(), self.palette, w, h, {})

    def _describe(self) -> None:
        self.query_one("#facts", Static).update(track_facts(self.track(), self))
        self.query_one("#side-map").refresh()

    def on_form_changed(self, event: Form.Changed) -> None:
        self._describe()


def track_facts(track: Track, screen: PitWallScreen) -> Text:
    p, s, spec = screen.palette, screen.settings, track.spec
    text = Text(style=p.fg)
    text.append(f"{spec.name}", style=f"bold {p.accent}")
    text.append(f"  {spec.location}\n", style=p.dim)
    text.append(f"{spec.description}\n")
    text.append(f"{s.distance(spec.length_km)}  {spec.laps} laps  {len(track.corners)} corners", style=p.dim)
    text.append("\n")
    for label, value in (
        ("Tyre wear", (spec.abrasion - 0.6) / 0.7),
        ("Passing", spec.overtaking),
        ("Rain risk", spec.climate.rain_chance * 2),
    ):
        text.append(f"{label:<10}", style=p.dim)
        text.append_text(render.bar(value, 12, p.zone, p.panel))
        text.append(" low" if value < 0.35 else " medium" if value < 0.65 else " high", style=p.fg)
        text.append("\n")
    text.append(f"Pit loss  {spec.pit_loss_s:.1f}s   Top {s.speed_text(track.top_speed)}", style=p.dim)
    return text


WEATHER = [
    ("random", "Local climate"),
    ("dry", "Dry"),
    ("light_rain", "Light rain"),
    ("storm", "Storm"),
    ("drying", "Wet, drying out"),
    ("changeable", "Changeable"),
]
PRESETS: list[tuple[str, dict[str, object]]] = [
    ("Custom", {}),
    ("Sunday Sprint", {"length": 25, "weather": "dry"}),
    ("Street Fight", {"track": "port_caldera", "length": 50, "weather": "dry"}),
    ("Monsoon", {"track": "tamarind", "length": 50, "weather": "storm"}),
    ("Night Shift", {"track": "samaar", "length": 50, "weather": "dry"}),
    ("Mountain Roulette", {"track": "kesselhorn", "length": 50, "weather": "changeable"}),
    ("Full Distance", {"length": 100, "weather": "random"}),
]
LENGTHS = [(25, "Short (25%)"), (50, "Half (50%)"), (75, "Long (75%)"), (100, "Full (100%)")]


def team_choice(label: str = "Team", index: int = 5, key: str = "team") -> Choice:
    return Choice(key, label, [(t.id, t.name) for t in load_grid().teams], index, "Lower down the list is harder.")


def track_choice() -> Choice:
    return Choice("track", "Circuit", [(s.id, s.name) for s in track_specs().values()], hint="Where to race.")


def difficulty_choice(current: str) -> Choice:
    options: list[tuple[object, str]] = [(d, d) for d in DIFFICULTIES]
    return Choice("difficulty", "Rivals", options, hint="How sharp the other strategists are.").select(current)


def quick_config(
    values: dict[str, object], teams: list[str], seed: int | None = None
) -> tuple[RaceConfig, list[list[int]]]:
    """Build a race from form values. Returns the config and the car indices of each human team."""
    spec = track_specs()[str(values["track"])]
    seed = random.randrange(10**9) if seed is None else seed
    entries = default_entries(load_grid())
    rng = random.Random(f"grid:{seed}")
    entries.sort(key=lambda e: -(e.power + e.aero + 0.9 * e.pace) + rng.gauss(0, 6))
    crews = [[i for i, e in enumerate(entries) if e.team_id == t] for t in teams]
    laps = max(8, round(spec.laps * int(str(values["length"])) / 100))
    config = RaceConfig(
        track=spec,
        entries=entries,
        seed=seed,
        laps=laps,
        controlled=[i for crew in crews for i in crew],
        weather=str(values["weather"]),
        difficulty=DIFFICULTIES[str(values["difficulty"])],
        title=str(values.get("title", "Quick race")),
    )
    return config, crews


class QuickRace(RaceSetup):
    heading = "QUICK RACE"

    def choices(self) -> list[Choice]:
        presets: list[tuple[object, str]] = [(name, name) for name, _ in PRESETS]
        return [
            Choice("preset", "Preset", presets, hint="Ready-made races; tweak anything afterwards."),
            track_choice(),
            team_choice(),
            Choice("length", "Distance", list(LENGTHS), 1, "Share of the full race distance."),
            Choice("weather", "Weather", list(WEATHER), hint="Local climate uses the circuit's own rain risk."),
            difficulty_choice(self.settings.difficulty),
        ]

    def on_form_changed(self, event: Form.Changed) -> None:
        if event.choice.key == "preset":
            for key, value in dict(PRESETS)[event.choice.value].items():
                self.form[key].select(value)
            self.form.refresh()
        elif event.choice.key in ("track", "length", "weather"):
            self.form["preset"].index = 0
        self._describe()

    def on_form_submitted(self, event: Form.Submitted) -> None:
        values = self.form.values()
        config, crews = quick_config(values, [values["team"]])
        launch(self, config, crews, "quick")


def launch(screen: PitWallScreen, config: RaceConfig, crews: list[list[int]], mode: str, **extra: object) -> None:
    """Start a stand-alone race; record it and show the report afterwards."""
    app = screen.pit_app
    session = RaceSession.from_config(config, crews)
    for key, value in extra.items():
        setattr(session, key, value)

    def done(race: Race) -> None:
        app.record_race(race, mode)
        app.show_report(race, config.controlled)

    session.on_done = done
    app.start_race(session)


class ReportScreen(PitWallScreen):
    """Tabbed post-race charts."""

    BINDINGS = [
        Binding("left", "page(-1)", "◀ ▶ page"),
        Binding("right,tab", "page(1)", "Next", show=False),
        Binding("x", "export", "Export CSV + HTML"),
        Binding("escape,enter,q", "close", "Done"),
    ]

    def __init__(self, race: Race, mine: list[int], after: Callable[[], object] | None = None) -> None:
        super().__init__()
        self.race = race
        self.mine = set(mine)
        self.after = after
        self.page = 0

    def compose(self) -> ComposeResult:
        yield TitleBar(f"RACE REPORT  {self.race.track.name}", f"{self.race.config.laps} laps")
        yield Static("", id="page-tabs")
        yield Sheet(self._draw, id="sheet")
        yield Footer()

    def on_mount(self) -> None:
        self._tabs()
        self.query_one("#sheet").focus()

    def _draw(self, width: int) -> Text:
        return PAGES[self.page][1](self.race, self.palette, width, self.mine)

    def _tabs(self) -> None:
        p = self.palette
        text = Text(no_wrap=True)
        for i, (name, _) in enumerate(PAGES):
            text.append(f" {name} ", style=f"bold {p.bg} on {p.accent}" if i == self.page else p.dim)
            text.append(" ")
        self.query_one("#page-tabs", Static).update(text)

    def action_page(self, step: int) -> None:
        self.page = (self.page + step) % len(PAGES)
        self._tabs()
        self.query_one("#sheet", Sheet).show(self._draw)

    def action_export(self) -> None:
        from ..stats.export import export_race

        try:
            paths = export_race(self.race)
        except OSError as exc:
            self.notify(f"Export failed: {exc}", severity="error")
            return
        self.notify(f"Saved {paths[0].name} and {paths[1].name} in {paths[0].parent}", timeout=8)

    def action_close(self) -> None:
        self.app.pop_screen()
        if self.after:
            self.after()
