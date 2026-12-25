"""Career screens: save list, team headquarters, the race weekend and the winter."""

from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Input, OptionList, Static
from textual.widgets.option_list import Option

from ..career import season as rules
from ..career.development import BRANCHES, TREE
from ..career.models import PARTS, Career, DriverState
from ..career.save import SaveError, free_name, list_saves, load_career, save_career
from ..session import RaceSession
from ..settings import DIFFICULTIES
from ..sim.engine import Race
from ..sim.loader import build_track, load_grid, track_specs
from ..sim.models import fmt_time
from ..sim.sessions import KNOCKOUT, PRACTICE_RUNS, Programme, QualiCall, Release, Risk
from ..sim.strategy import StrategyModel
from ..sim.tyres import DRY, Compound, TyreSet
from .base import Choice, Form, PitWallScreen, Sheet, TitleBar
from .menus import difficulty_choice, team_choice
from .palette import Palette
from .race import Pane
from .render import bar, fit, track_map


def money(value: float) -> str:
    return f"{value:,.1f}M"


# -- choosing a career ------------------------------------------------------------------------


class CareerMenu(PitWallScreen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back"), Binding("d", "delete", "Delete save")]

    def compose(self) -> ComposeResult:
        yield TitleBar("CAREER")
        yield OptionList(id="saves")
        yield Footer()

    def on_mount(self) -> None:
        self.reload()

    def on_screen_resume(self) -> None:
        self.reload()

    def reload(self) -> None:
        self.saves = list_saves()
        menu = self.query_one("#saves", OptionList)
        menu.clear_options()
        menu.add_option(Option("+ Start a new career", id="new"))
        for i, info in enumerate(self.saves):
            label = info.label if not info.error else f"{info.label}  (unreadable: {info.error})"
            menu.add_option(Option(Text(label), id=str(i), disabled=bool(info.error)))
        menu.highlighted = 0
        menu.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id == "new":
            self.app.push_screen(NewCareer())
            return
        try:
            career = load_career(self.saves[int(str(event.option.id))].path)
        except SaveError as exc:
            self.notify(str(exc), severity="error")
            return
        self.app.push_screen(Headquarters(career))

    def action_delete(self) -> None:
        menu = self.query_one("#saves", OptionList)
        if not menu.highlighted:
            return
        info = self.saves[menu.highlighted - 1]

        def remove() -> None:
            info.path.unlink(missing_ok=True)
            self.reload()

        self.pit_app.confirm(f"Delete the career save '{info.path.stem}'? This cannot be undone.", remove)


class NewCareer(PitWallScreen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        yield TitleBar("NEW CAREER", "TAB to the name, ENTER to begin")
        yield Form([team_choice(), difficulty_choice(self.settings.difficulty)], id="form")
        yield Input(value="My career", placeholder="Career name", max_length=30, id="name")
        yield Static("", id="facts")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#form").focus()
        self._describe()

    def on_form_changed(self, event: Form.Changed) -> None:
        self._describe()

    def _describe(self) -> None:
        p = self.palette
        grid = load_grid()
        team = grid.team(self.query_one("#form", Form)["team"].value)
        text = Text(style=p.fg)
        text.append(f"{team.name}", style=f"bold {team.color}")
        text.append(f"  {team.motto}\n", style=p.dim)
        for label, value in (
            ("Power", team.power),
            ("Aero", team.aero),
            ("Reliability", team.reliability),
            ("Pit crew", team.pit_crew),
            ("Money", team.budget),
        ):
            text.append(f"{label:<12}", style=p.dim)
            text.append_text(bar((value - 40) / 60, 24, p.zone, p.panel))
            text.append(f" {value:.0f}\n")
        text.append("Drivers: " + " and ".join(d.name for d in grid.team_drivers(team.id)))
        self.query_one("#facts", Static).update(text)

    def on_input_submitted(self) -> None:
        self._begin()

    def on_form_submitted(self) -> None:
        self._begin()

    def _begin(self) -> None:
        form = self.query_one("#form", Form)
        name = free_name(self.query_one("#name", Input).value.strip() or "My career")
        skill = DIFFICULTIES[form["difficulty"].value]
        career = rules.new_career(name, form["team"].value, random.randrange(10**9), skill)
        self.app.pop_screen()
        self.app.push_screen(Headquarters(career))


# -- pages ------------------------------------------------------------------------------------


def head(text: str, p: Palette, width: int) -> Text:
    return Text().append(fit(f" {text}", width) + "\n", style=f"bold {p.fg} on {p.panel}")


def overview(c: Career, p: Palette, width: int) -> Text:
    out = Text()
    teams = [s.id for s in rules.team_standings(c)]
    out.append(f"{c.player.name}", style=f"bold {c.player.color}")
    out.append(f"  Season {c.season}", style=p.fg)
    out.append(f"  P{teams.index(c.team) + 1} in the championship\n", style=p.accent)
    if c.season_over:
        out.append("The season is over.\n", style=p.good)
    else:
        spec = track_specs()[rules.current_track_id(c)]
        out.append(f"Next: {spec.name}\n", style=f"bold {p.fg}")
        out.append(f"{spec.description}\n", style=p.dim)
    out.append_text(head("CAR", p, width))
    for label, attr in (("Power", "power"), ("Aero", "aero"), ("Reliability", "reliability"), ("Pit crew", "pit_crew")):
        value = getattr(c.player, attr)
        rank = 1 + sum(getattr(t, attr) > value for t in c.teams)
        out.append(f" {label:<12}", style=p.dim)
        out.append_text(bar((value - 50) / 50, max(8, width - 27), p.zone, p.panel))
        out.append(f" {value:4.1f}  {rank:>2}/10\n", style=p.fg)
    out.append_text(head("DRIVERS", p, width))
    for d in c.team_drivers(c.team):
        out.append(f" {d.name:<20}", style=f"bold {p.fg}")
        out.append(f" pace {d.pace:.0f} mood {d.morale:.0f} ", style=p.fg)
        word = "happy" if d.morale > 70 else "steady" if d.morale > 45 else "unhappy"
        out.append(f"{word}\n", style=p.good if d.morale > 70 else p.fg if d.morale > 45 else p.bad)
    out.append_text(head("NEWS", p, width))
    for line in c.news[:8]:
        out.append(f" {line}\n", style=p.dim)
    return out


def standings(c: Career, p: Palette, width: int) -> Text:
    out = head("DRIVERS", p, width)
    known = {d.id: d for d in c.drivers}
    for n, s in enumerate(rules.driver_standings(c), 1):
        d = known.get(s.id)
        if d is None:
            continue
        team = c.team_state(d.team) if d.team else None
        out.append(f"{n:>3} ", style=p.dim)
        out.append("▌", style=team.color if team else p.dim)
        out.append(f"{d.name:<20}", style=f"bold {p.accent}" if d.team == c.team else p.fg)
        out.append(f"{s.points:>4.0f} pts {s.wins:>2} wins {s.podiums:>2} pod\n", style=p.fg)
    out.append("\n")
    out.append_text(head("TEAMS", p, width))
    for n, s in enumerate(rules.team_standings(c), 1):
        t = c.team_state(s.id)
        out.append(f"{n:>3} ", style=p.dim)
        out.append("▌", style=t.color)
        out.append(f"{t.name:<23}", style=f"bold {p.accent}" if t.id == c.team else p.fg)
        out.append(f"{s.points:>4.0f} pts {s.wins:>2} wins\n", style=p.fg)
    return out


def calendar(c: Career, p: Palette, width: int) -> Text:
    out = head(f"SEASON {c.season} CALENDAR", p, width)
    specs = track_specs()
    codes = {d.id: d.code for d in c.drivers}
    for i, track_id in enumerate(c.calendar):
        now = i == c.round
        out.append(f"{'►' if now else ' '}{i + 1:>2} ", style=p.accent)
        out.append(f"{fit(specs[track_id].name, 27)}", style=f"bold {p.fg}" if now else p.fg)
        if i < len(c.results):
            lines = c.results[i].lines
            winner = next(x for x in lines if x.position == 1)
            ours = "/".join(f"P{x.position}" if x.status == "Finished" else "DNF" for x in lines if x.team == c.team)
            out.append(f" {codes.get(winner.driver, '?')} won, us {ours}", style=p.dim)
        out.append("\n")
    out.append("\n")
    out.append_text(head(f"RULES: {c.rules.title}", p, width))
    out.append(f" {c.rules.text}\n Budget cap {money(c.rules.budget_cap)}. ", style=p.fg)
    out.append(f"{c.rules.allocation} engines and gearboxes per car.\n", style=p.fg)
    if c.history:
        out.append("\n")
        out.append_text(head("ROLL OF HONOUR", p, width))
        for s in c.history:
            out.append(f" S{s.season}: {s.driver_champion} / {s.team_champion}", style=p.fg)
            out.append(f"  (us P{s.player_team_position})\n", style=p.dim)
    return out


def finance(c: Career, p: Palette, width: int) -> Text:
    t = c.player
    out = head("FINANCE", p, width)
    salaries = sum(d.salary for d in c.team_drivers(t.id)) / len(c.calendar)
    rows = [
        ("Cash", money(t.cash)),
        ("Development", f"{money(t.spent)} of {money(c.rules.budget_cap)} cap"),
        ("Salaries per race", money(salaries)),
        ("Running costs", f"{money(rules.running_costs(t))} per race"),
    ]
    if t.sponsor:
        rows.append(("Sponsor", f"{t.sponsor.name}, {money(t.sponsor.base)} per race"))
        rows.append(("Sponsor bonus", f"{money(t.sponsor.bonus)} for P{t.sponsor.target} or better"))
    for label, value in rows:
        out.append(f" {label:<19}", style=p.dim)
        out.append(f"{value}\n", style=p.fg)
    out.append("\n Spending against the budget cap:\n ", style=p.dim)
    out.append_text(bar(t.spent / c.rules.budget_cap, max(10, width - 4), p.zone, p.panel))
    return out


# -- headquarters -------------------------------------------------------------------------------

PAGES: dict[str, Callable[[Career, Palette, int], Text]] = {
    "go": overview,
    "standings": standings,
    "calendar": calendar,
    "finance": finance,
}


class Headquarters(PitWallScreen):
    """The hub between races."""

    BINDINGS = [Binding("escape", "leave", "Save and exit"), Binding("x", "export", "Export standings")]

    def __init__(self, career: Career) -> None:
        super().__init__()
        self.career = career

    def compose(self) -> ComposeResult:
        yield TitleBar(f"HEADQUARTERS  {self.career.name}")
        with Horizontal(classes="row"):
            with Vertical(id="hq-left"):
                yield Static("", id="hq-cash")
                yield OptionList(id="hq-menu")
            yield Sheet(self._page, id="hq-page")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_menu()
        self.store()

    def on_screen_resume(self) -> None:
        self.refresh_menu()

    def _page(self, width: int) -> Text:
        menu = self.query_one("#hq-menu", OptionList)
        key = "go"
        if menu.highlighted is not None and menu.option_count:
            key = str(menu.get_option_at_index(menu.highlighted).id)
        return PAGES.get(key, overview)(self.career, self.palette, width)

    def refresh_menu(self) -> None:
        c = self.career
        menu = self.query_one("#hq-menu", OptionList)
        keep = menu.highlighted or 0
        menu.clear_options()
        if c.season_over:
            go = "► Driver market" if c.offers_open else "► Season report"
        else:
            stage = {"practice": "Practice", "qualifying": "Qualifying", "race": "Race"}[c.weekend.stage]
            go = f"► {stage}, round {c.round + 1}"
        items = [("go", go), ("standings", "Standings"), ("calendar", "Calendar"), ("develop", "Development")]
        items += [("parts", "Parts"), ("finance", "Finance"), ("sponsor", "Sponsor"), ("exit", "Save and exit")]
        for key, label in items:
            menu.add_option(Option(label, id=key, disabled=key == "sponsor" and bool(c.results)))
        menu.highlighted = min(keep, menu.option_count - 1)
        menu.focus()
        where = f" Cash {money(c.player.cash)}\n Season {c.season}, race {min(c.round + 1, len(c.calendar))}"
        self.query_one("#hq-cash", Static).update(Text(where, style=self.palette.accent))
        self.query_one("#hq-page", Sheet).redraw()

    def on_option_list_option_highlighted(self) -> None:
        self.query_one("#hq-page", Sheet).show(self._page)

    def store(self) -> None:
        try:
            save_career(self.career)
        except OSError as exc:
            self.notify(f"Career not saved: {exc}", severity="error")

    def action_export(self) -> None:
        from ..stats.export import export_standings

        try:
            paths = export_standings(self.career)
        except OSError as exc:
            self.notify(f"Export failed: {exc}", severity="error")
            return
        self.notify(f"Saved {paths[0].name} and {paths[1].name} in {paths[0].parent}", timeout=8)

    def action_leave(self) -> None:
        self.store()
        self.app.pop_screen()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        if key == "exit":
            self.action_leave()
        elif key == "go":
            self.go()
        elif key == "develop":
            self.app.push_screen(Development(self.career))
        elif key == "parts":
            self.app.push_screen(Parts(self.career))
        elif key == "sponsor":
            self.app.push_screen(SponsorPick(self.career))
        else:
            self.query_one("#hq-page").focus()

    def go(self) -> None:
        c = self.career
        if c.season_over:
            self.app.push_screen(WinterMarket(self) if c.offers_open else SeasonReport(self))
        elif c.weekend.stage == "practice":
            self.app.push_screen(Practice(self))
        elif c.weekend.stage == "qualifying":
            self.app.push_screen(QualifyingScreen(self))
        else:
            self.app.push_screen(RaceBriefing(self))


class ListScreen(PitWallScreen):
    """Option list on top, details for the highlighted entry below."""

    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]
    heading = ""

    def compose(self) -> ComposeResult:
        yield TitleBar(self.heading)
        yield OptionList(id="items")
        yield Static("", id="detail")
        yield Footer()

    def on_mount(self) -> None:
        self.reload()

    def items(self) -> list[tuple[str, Text]]:
        raise NotImplementedError

    def detail(self, key: str) -> Text:
        return Text("")

    def reload(self) -> None:
        menu = self.query_one("#items", OptionList)
        keep = menu.highlighted or 0
        menu.clear_options()
        for key, label in self.items():
            menu.add_option(Option(label, id=key))
        if menu.option_count:
            menu.highlighted = min(keep, menu.option_count - 1)
        menu.focus()

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        self.query_one("#detail", Static).update(self.detail(str(event.option.id)))

    def attempt(self, action: Callable[[], object]) -> bool:
        """Run a career action, showing the reason if the rules forbid it."""
        try:
            action()
        except rules.CareerError as exc:
            self.notify(str(exc), severity="warning")
            return False
        self.reload()
        return True


class Development(ListScreen):
    heading = "DEVELOPMENT"

    def __init__(self, career: Career) -> None:
        super().__init__()
        self.career = career

    def items(self) -> list[tuple[str, Text]]:
        p, team = self.palette, self.career.player
        active = {x.upgrade: x.races_left for x in team.projects}
        out = []
        for branch in BRANCHES:
            for u in (u for u in TREE.values() if u.branch == branch):
                if u.id in team.upgrades:
                    mark, style = "✔ on the car", p.good
                elif u.id in active:
                    mark, style = f"… {active[u.id]} race(s) left", p.warn
                elif all(n in team.upgrades for n in u.needs):
                    mark, style = (
                        f"{money(u.cost):>6}  {u.races} race(s)",
                        "",
                    )  # default ink stays readable on the cursor
                else:
                    mark, style = "✖ locked", p.dim
                out.append((u.id, Text(f"{branch:<12}{u.name:<27}{mark}", style=style, no_wrap=True)))
        return out

    def detail(self, key: str) -> Text:
        p, u, team = self.palette, TREE[key], self.career.player
        text = Text(style=p.fg)
        text.append(f"{u.name}: ", style=f"bold {p.accent}")
        text.append(f"{u.effect()}. {u.text}\n")
        if u.needs:
            text.append(f"Needs {', '.join(TREE[n].name for n in u.needs)}.\n", style=p.dim)
        left = self.career.rules.budget_cap - team.spent
        text.append(f"Cash {money(team.cash)}   Left under the cap {money(left)}   ENTER to start work", style=p.dim)
        return text

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        if self.attempt(lambda: rules.start_upgrade(self.career, key)):
            self.notify(f"Work begins on: {TREE[key].name}")


class Parts(ListScreen):
    heading = "PARTS ALLOCATION"

    def __init__(self, career: Career) -> None:
        super().__init__()
        self.career = career

    def items(self) -> list[tuple[str, Text]]:
        p, c = self.palette, self.career
        out = []
        for d, parts in zip(c.team_drivers(c.team), c.player.parts, strict=False):
            for name in PARTS:
                s = parts.get(name)
                loss = rules.part_penalty(s.age)
                text = Text(f"{d.name:<20} {name:<8}")
                text.append(f" {s.age:>2} races old  unit {s.used}/{c.rules.allocation}  ")
                text.append(f"reliability -{loss:.0f}", style=p.good if loss < 4 else p.warn if loss < 10 else p.bad)
                out.append((f"{d.id}:{name}", text))
        return out

    def detail(self, key: str) -> Text:
        c = self.career
        driver_id, part = key.split(":")
        ids = [d.id for d in c.team_drivers(c.team)]
        s = c.player.parts[ids.index(driver_id)].get(part)
        text = Text(f"ENTER fits a new {part} for {money(rules.PART_COST)}. ", style=self.palette.fg)
        if s.used >= c.rules.allocation:
            text.append(
                f"This goes over the allocation: {rules.PART_GRID_PENALTY} grid places.", style=self.palette.bad
            )
        else:
            text.append(f"{c.rules.allocation - s.used} left before grid penalties start.", style=self.palette.dim)
        return text

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        driver_id, part = str(event.option.id).split(":")
        if self.attempt(lambda: rules.fit_part(self.career, driver_id, part)):
            self.notify(f"New {part} fitted.")


class SponsorPick(ListScreen):
    heading = "TITLE SPONSOR"

    def __init__(self, career: Career) -> None:
        super().__init__()
        self.career = career
        self.offers = rules.sponsor_offers(career)

    def items(self) -> list[tuple[str, Text]]:
        now = self.career.player.sponsor
        out = []
        for i, s in enumerate(self.offers):
            mark = "✔ " if now and now.name == s.name else "  "
            text = f"{mark}{s.name:<20} {money(s.base)} per race, +{money(s.bonus)} for P{s.target} or better"
            out.append((str(i), Text(text)))
        return out

    def detail(self, key: str) -> Text:
        return Text("ENTER to sign. The deal is fixed once the first race has been run.", style=self.palette.dim)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.career.player.sponsor = self.offers[int(str(event.option.id))]
        self.reload()


# -- the weekend ----------------------------------------------------------------------------------

PROGRAMMES: list[tuple[Any, str]] = [
    (Programme.LONG_SOFT, "Long run, soft"),
    (Programme.LONG_MEDIUM, "Long run, medium"),
    (Programme.LONG_HARD, "Long run, hard"),
    (Programme.SETUP, "Setup work"),
    (Programme.QUALI_SIM, "Qualifying sim"),
]


class Practice(PitWallScreen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, hq: Headquarters) -> None:
        super().__init__()
        self.hq = hq
        self.career = hq.career
        self.track = build_track(track_specs()[rules.current_track_id(self.career)])

    def compose(self) -> ComposeResult:
        c = self.career
        rows = []
        defaults = (
            [Programme.LONG_MEDIUM, Programme.SETUP, Programme.QUALI_SIM],
            [Programme.LONG_SOFT, Programme.LONG_HARD, Programme.SETUP],
        )
        hint = "Long runs teach the strategy predictor about a tyre. Setup work is worth lap time in the race."
        for n, d in enumerate(c.team_drivers(c.team)):
            for run in range(PRACTICE_RUNS):
                choice = Choice(f"{d.id}:{run}", f"{d.code} run {run + 1}", list(PROGRAMMES), hint=hint)
                rows.append(choice.select(defaults[n % 2][run]))
        yield TitleBar(f"PRACTICE  {self.track.name}", "ENTER to run")
        with Horizontal(classes="row"):
            yield Form(rows, id="form", label_width=11)
            yield Pane(lambda w, h: track_map(None, self.track, self.palette, w, h, {}), "side-map")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#form").focus()

    def on_form_submitted(self, event: Form.Submitted) -> None:
        plan: dict[str, list[Programme]] = {}
        for key, value in event.form.values().items():
            plan.setdefault(key.split(":")[0], []).append(value)
        rules.practice(self.career, plan)
        self.hq.store()
        self.app.pop_screen()
        self.app.push_screen(PracticeReport(self.hq))


def practice_text(c: Career, p: Palette, width: int) -> Text:
    out = head("PRACTICE NOTES", p, width)
    for line in c.weekend.log:
        out.append(f" {line}\n", style=p.fg)
    out.append("\n")
    out.append_text(head("TYRE KNOWLEDGE", p, width))
    for compound in DRY:
        known = c.weekend.knowledge.get(compound.value, 0.0)
        out.append(f" {compound.value:<8}", style=f"bold {p.tyre(compound)}")
        out.append_text(bar(known, 16, p.zone, p.panel))
        life = c.weekend.measured_life.get(compound.value)
        text = f" cliff after about {life:.0f} laps" if life else " no data: predictions will be guesses"
        out.append(f" {known * 100:>3.0f}%{text}\n", style=p.fg if life else p.dim)
    return out


class PracticeReport(PitWallScreen):
    BINDINGS = [Binding("enter,escape", "done", "Continue")]

    def __init__(self, hq: Headquarters) -> None:
        super().__init__()
        self.hq = hq

    def compose(self) -> ComposeResult:
        yield TitleBar("PRACTICE REPORT")
        yield Sheet(lambda w: practice_text(self.hq.career, self.palette, w), id="sheet")
        yield Footer()

    def action_done(self) -> None:
        self.app.pop_screen()
        self.app.push_screen(QualifyingScreen(self.hq))


RELEASES: list[tuple[Any, str]] = [(Release.EARLY, "Early"), (Release.MIDDLE, "Middle"), (Release.LATE, "Late")]
RISKS: list[tuple[Any, str]] = [(Risk.BANKER, "Banker lap"), (Risk.NORMAL, "Normal"), (Risk.ALL_IN, "All in")]


class QualifyingScreen(PitWallScreen):
    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, hq: Headquarters) -> None:
        super().__init__()
        self.hq = hq
        self.career = hq.career
        self.session = rules.make_qualifying(self.career)
        self.mine = {e.driver_id for e in self.session.entries if e.team_id == self.career.team}

    def compose(self) -> ComposeResult:
        yield TitleBar("QUALIFYING", "three knockout rounds")
        with Horizontal(classes="row"):
            with Vertical(classes="half"):
                yield Static("", id="facts")
                yield Form(self._choices(), id="form", label_width=11)
            yield Sheet(self._results, id="sheet", classes="half")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#form").focus()
        self._update()

    def _alive(self) -> list[int]:
        return [i for i in self.session.alive if self.session.entries[i].driver_id in self.mine]

    def _choices(self) -> list[Choice]:
        rows = []
        when = "Late has the most grip and the most traffic. Early beats incoming rain."
        nerve = "All in is quicker, but the lap may be deleted."
        for i in self._alive():
            code = self.session.entries[i].code
            rows.append(Choice(f"{i}:release", f"{code} exit", list(RELEASES), 1, when))
            rows.append(Choice(f"{i}:risk", f"{code} risk", list(RISKS), 1, nerve))
        return rows

    def _update(self) -> None:
        p, s = self.palette, self.session
        text = Text(style=p.fg)
        if s.finished:
            text.append("Qualifying is over.\n", style=f"bold {p.good}")
            text.append("ENTER for the race briefing.")
        else:
            limit = f"top {KNOCKOUT[s.round]} go through" if s.round < 2 else "for pole position"
            text.append(f"ROUND {s.round + 1}: {limit}\n", style=f"bold {p.accent}")
            text.append(f"Sky: {s.outlook()}\n", style=p.wet)
            text.append("ENTER to send them out." if self._alive() else "Both our cars are out. ENTER to continue.")
        self.query_one("#facts", Static).update(text)
        self.query_one("#sheet", Sheet).show(self._results)

    def _results(self, width: int) -> Text:
        p, s = self.palette, self.session
        if not s.results:
            return Text("Times appear here.", style=p.dim)
        out = head(f"ROUND {len(s.results)}", p, width)
        best = s.results[-1][0].time or 0.0
        cut = KNOCKOUT[len(s.results) - 1] if len(s.results) < 3 else 99
        for n, lap in enumerate(s.results[-1], 1):
            e = s.entries[lap.entry]
            out.append(f"{n:>2} ", style=p.dim if n > cut else "bold")
            out.append("▌", style=e.color)
            out.append(f"{e.code} ", style=f"bold {p.accent}" if e.driver_id in self.mine else p.fg)
            gap = "" if n == 1 or lap.time is None else f"+{lap.time - best:.3f}"
            out.append(f"{fmt_time(lap.time)} {gap:<7}", style=p.dim if n > cut else p.fg)
            out.append(f"{'out ' if n > cut else ''}{lap.note}\n", style=p.dim)
        return out

    def on_form_submitted(self, event: Form.Submitted) -> None:
        if self.session.finished:
            rules.finish_qualifying(self.career, self.session)
            self.hq.store()
            self.app.pop_screen()
            self.app.push_screen(RaceBriefing(self.hq))
            return
        values = event.form.values()
        calls = {i: QualiCall(values[f"{i}:release"], values[f"{i}:risk"]) for i in self._alive()}
        self.session.run_round(calls)
        event.form.set_choices([] if self.session.finished else self._choices())
        self._update()

    def action_back(self) -> None:
        if self.session.results and not self.session.finished:
            self.pit_app.confirm("Abandon this session? It restarts from round 1.", lambda: self.app.pop_screen())
        elif not self.session.finished:
            self.app.pop_screen()


class RaceBriefing(PitWallScreen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, hq: Headquarters) -> None:
        super().__init__()
        self.hq = hq
        self.career = hq.career
        self.distance = hq.settings.race_length / 100
        self.config = rules.race_config(self.career, self.distance)
        self.preview = Race(self.config)  # only used to look at the sky before the start

    def compose(self) -> ComposeResult:
        rows = []
        model = self.preview.model
        wet = self.preview.weather.mean_water()
        default = model.start_plan(self.config.laps)[0]
        if wet > 0.12:
            default = Compound.WET if wet > 0.58 else Compound.INTER
        options: list[tuple[Any, str]] = [(c, c.value.capitalize()) for c in Compound]
        for i in self.config.controlled:
            e = self.config.entries[i]
            choice = Choice(e.driver_id, f"{e.code} (P{i + 1})", options, hint="The tyre this car starts on.")
            rows.append(choice.select(default))
        yield TitleBar(f"RACE BRIEFING  {self.config.track.name}", f"{self.config.laps} laps")
        with Horizontal(classes="row"):
            with Vertical(classes="half"):
                yield Form(rows, id="form", label_width=11)
                yield Static(self._plans(model), id="facts")
            yield Sheet(self._grid, id="sheet", classes="half")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#form").focus()

    def _plans(self, model: StrategyModel) -> Text:
        p = self.palette
        text = Text(style=p.fg)
        points = self.preview.weather.forecast()
        text.append("Rain: ", style=p.dim)
        text.append(" ".join(f"+{int(q.minutes)}m {q.chance * 100:.0f}%" for q in points[1:5]), style=p.wet)
        text.append("\n\nDry strategies by starting tyre\n", style=f"bold {p.accent}")
        plans = [(c, model.best_plan(self.config.laps, TyreSet(c), {c})) for c in DRY]
        best = min(plan.cost for _, plan in plans)
        for c, plan in sorted(plans, key=lambda x: x[1].cost):
            text.append(f" {c.value:<7}", style=f"bold {p.tyre(c)}")
            text.append(f"{plan.describe():<20} +{plan.cost - best:.0f}s\n")
        return text

    def _grid(self, width: int) -> Text:
        p = self.palette
        out = head("STARTING GRID", p, width)
        for i, e in enumerate(self.config.entries):
            out.append(f"{i + 1:>2} ", style=p.dim)
            out.append("▌", style=e.color)
            out.append(f"{e.driver}\n", style=f"bold {p.accent}" if e.team_id == self.career.team else p.fg)
        return out

    def on_form_submitted(self, event: Form.Submitted) -> None:
        config = rules.race_config(self.career, self.distance, event.form.values())
        session = RaceSession.from_config(config)
        session.tyre_bias = rules.tyre_bias(self.career)
        session.on_done = self._finished
        app = self.pit_app
        app.pop_screen()
        app.start_race(session)

    def _finished(self, race: Race) -> None:
        hq = self.hq
        app = hq.pit_app
        ledger = rules.apply_race(hq.career, race)
        hq.store()
        app.record_race(race, "career")
        app.show_report(race, race.config.controlled, lambda: app.push_screen(Payday(ledger, hq.career)))


class Payday(PitWallScreen):
    BINDINGS = [Binding("enter,escape", "app.pop_screen", "Back to headquarters")]

    def __init__(self, ledger: dict[str, float], career: Career) -> None:
        super().__init__()
        self.ledger = ledger
        self.career = career

    def compose(self) -> ComposeResult:
        yield TitleBar("THE MONDAY AFTER")
        yield Sheet(self._draw, id="sheet")
        yield Footer()

    def _draw(self, width: int) -> Text:
        p = self.palette
        out = head("INCOME AND COSTS", p, width)
        for name, value in self.ledger.items():
            out.append(f" {name:<22}", style=p.dim)
            out.append(f"{value:>+7.2f}M\n", style=p.good if value >= 0 else p.bad)
        total = sum(self.ledger.values())
        out.append(f" {'Total':<22}{total:>+7.2f}M\n", style=f"bold {p.fg}")
        out.append(f" {'Cash in the bank':<22}{self.career.player.cash:>7.2f}M\n\n", style=p.fg)
        out.append_text(standings(self.career, p, width))
        return out


# -- winter ---------------------------------------------------------------------------------------


class SeasonReport(PitWallScreen):
    BINDINGS = [Binding("enter", "done", "To the driver market"), Binding("escape", "app.pop_screen", "Back")]

    def __init__(self, hq: Headquarters) -> None:
        super().__init__()
        self.hq = hq
        self.career = hq.career

    def compose(self) -> ComposeResult:
        yield TitleBar(f"SEASON {self.career.season} REPORT")
        yield Sheet(self._draw, id="sheet")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#sheet").focus()

    def _draw(self, width: int) -> Text:
        p, c = self.palette, self.career
        drivers, teams = rules.driver_standings(c), rules.team_standings(c)
        place = [t.id for t in teams].index(c.team) + 1
        out = Text(style=p.fg)
        out.append("★ CHAMPIONS ★\n", style=f"bold {p.accent}")
        out.append(f"{c.driver(drivers[0].id).name}", style=f"bold {p.best}")
        out.append(f" takes the drivers' title with {drivers[0].points:.0f} points.\n")
        out.append(f"{c.team_state(teams[0].id).name}", style=f"bold {p.best}")
        out.append(f" are team champions with {teams[0].points:.0f} points.\n\n")
        out.append(f"{c.player.name} finished P{place}. ", style="bold")
        verdicts = ("A perfect year.", "So close.", "On the podium of the season.", "Solid work.")
        out.append(verdicts[place - 1] if place <= 4 else "There is work to do this winter.")
        out.append("\n")
        ours = [(r, x) for r in c.results for x in r.lines if x.team == c.team and x.status == "Finished"]
        if ours:
            r, best = min(ours, key=lambda pair: pair[1].position)
            out.append(f"Best result: P{best.position} at {track_specs()[r.track].name}\n", style=p.dim)
        out.append("\n")
        out.append_text(standings(c, p, width))
        return out

    def action_done(self) -> None:
        rules.close_season(self.career)
        self.hq.store()
        self.app.pop_screen()
        self.app.push_screen(WinterMarket(self.hq))


class WinterMarket(ListScreen):
    heading = "DRIVER MARKET"
    BINDINGS = [
        Binding("plus,equals_sign,right", "raise_offer(0.5)", "+0.5M"),
        Binding("minus,left", "raise_offer(-0.5)", "-0.5M"),
        Binding("y", "years", "Years"),
        Binding("r", "release", "Release"),
        Binding("n", "next_season", "Next season"),
        Binding("escape", "app.pop_screen", "Back"),
    ]

    def __init__(self, hq: Headquarters) -> None:
        super().__init__()
        self.hq = hq
        self.career = hq.career
        self.extra = 0.0
        self.years = 2

    def _sorted(self) -> list[DriverState]:
        c = self.career
        free = sorted((d for d in c.drivers if not d.team), key=lambda d: -d.rating)
        return [*c.team_drivers(c.team), *free]

    def items(self) -> list[tuple[str, Text]]:
        _p, c = self.palette, self.career
        out = []
        for d in self._sorted():
            mine = d.team == c.team
            text = Text(style="bold" if mine else "", no_wrap=True)
            text.append(f"{'our' if mine else 'free':<5}{d.name:<21}{d.age:>3}  rated {d.rating:.0f}")
            text.append(f"  pace {d.pace:.0f}  peak {d.potential:.0f}  {money(rules.salary_for(d)):>5}")
            out.append((d.id, text))
        return out

    def _offer(self, d: DriverState) -> float:
        return max(0.5, round(rules.salary_for(d) + self.extra, 1))

    def detail(self, key: str) -> Text:
        p, c = self.palette, self.career
        d = c.driver(key)
        text = Text(style=p.fg)
        text.append(f"{d.name}", style=f"bold {p.accent}")
        text.append(f"  consistency {d.consistency:.0f}  tyres {d.tyre_management:.0f}  wet {d.wet_skill:.0f}")
        text.append(f"  racecraft {d.racecraft:.0f}")
        text.append(f"  {d.wins} wins, {d.titles} titles\n" if d.wins else "\n")
        if d.team == c.team:
            text.append(f"Under contract for {d.contract} more season(s) at {money(d.salary)}. R releases.\n")
        else:
            offer = self._offer(d)
            chance = rules.signing_chance(c, d, offer)
            text.append(
                f"Offer {money(offer)} for {self.years} season(s): about {chance * 100:.0f}% likely. ENTER offers.\n"
            )
        seats = 2 - len(c.team_drivers(c.team))
        text.append(f"Empty seats {seats} (filled for you if left open)   Cash {money(c.player.cash)}", style=p.dim)
        return text

    def _highlighted(self) -> str:
        menu = self.query_one("#items", OptionList)
        return str(menu.get_option_at_index(menu.highlighted or 0).id)

    def _refresh_detail(self) -> None:
        self.query_one("#detail", Static).update(self.detail(self._highlighted()))

    def action_raise_offer(self, step: float) -> None:
        self.extra = min(10.0, max(-3.0, self.extra + step))
        self._refresh_detail()

    def action_years(self) -> None:
        self.years = self.years % 3 + 1
        self._refresh_detail()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        d = self.career.driver(str(event.option.id))
        try:
            signed = rules.sign_driver(self.career, d.id, self._offer(d), self.years)
        except rules.CareerError as exc:
            self.notify(str(exc), severity="warning")
            return
        self.notify(f"{d.name} signs!" if signed else f"{d.name} turns you down.")
        self.hq.store()
        self.reload()

    def action_release(self) -> None:
        if self.attempt(lambda: rules.release_driver(self.career, self._highlighted())):
            self.hq.store()

    def action_next_season(self) -> None:
        new = rules.start_next_season(self.career)
        self.hq.store()
        self.app.pop_screen()
        self.notify(f"Season {self.career.season}: {new.title}. {new.text}", timeout=8)
