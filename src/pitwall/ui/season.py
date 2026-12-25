"""Season Sim screens: saves, the season hub, race cards, what-if editor and the model report."""

from __future__ import annotations

from collections.abc import Callable
from itertools import pairwise
from typing import Any

import numpy as np
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, OptionList, Static
from textual.widgets.option_list import Option

from ..f1.bridge import team_color
from ..f1.bundle import NoData, load_report, open_store
from ..f1.game import (
    GameError,
    League,
    Played,
    SavedSeason,
    free_name,
    list_saves,
    load_season,
    save_season,
    surprises,
)
from ..f1.lineage import lineage
from ..f1.points import rules_for
from ..f1.seasonsim import SeasonOdds
from ..f1.store import Store
from ..session import RaceSession
from ..sim.engine import Race
from ..sim.loader import user_dir
from .base import Choice, Form, PitWallScreen, Sheet, TitleBar
from .palette import Palette
from .render import bar, fit

SIMS = 10_000


def head(text: str, p: Palette, width: int) -> Text:
    return Text().append(fit(f" {text}", width) + "\n", style=f"bold {p.fg} on {p.panel}")


def percent(x: float) -> str:
    return "  -  " if x < 0.0005 else f"{x:>5.1%}" if x < 0.9995 else " 100%"


# -- choosing and creating ------------------------------------------------------------------------------


class SeasonMenu(PitWallScreen):
    BINDINGS = [Binding("escape", "app.pop_screen", "Back"), Binding("d", "delete", "Delete save")]

    def compose(self) -> ComposeResult:
        yield TitleBar("SEASON SIM", "real grids since 2010")
        yield OptionList(id="saves")
        yield Static("Data: Jolpica-F1 API. Unofficial fan project, not associated with Formula 1.", id="blurb")
        yield Footer()

    def on_mount(self) -> None:
        self.reload()

    def on_screen_resume(self) -> None:
        self.reload()

    def reload(self) -> None:
        self.saves = list_saves()
        menu = self.query_one("#saves", OptionList)
        menu.clear_options()
        menu.add_option(Option("+ Project the coming season", id="projection"))
        menu.add_option(Option("+ Replay a past season", id="replay"))
        menu.add_option(Option("  How good is the model?", id="model"))
        for i, info in enumerate(self.saves):
            label = f"  {info.label}" if not info.error else f"  {info.label}  (unreadable: {info.error})"
            menu.add_option(Option(Text(label), id=str(i), disabled=bool(info.error)))
        menu.highlighted = 0
        menu.focus()

    def open_store(self) -> Store | None:
        try:
            return open_store()
        except (NoData, OSError) as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return None

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        if key == "model":
            self.app.push_screen(ModelScreen())
            return
        store = self.open_store()
        if store is None:
            return
        if key in ("projection", "replay"):
            self.app.push_screen(NewSeason(store, key == "replay"))
            return
        try:
            league = League(store, load_season(self.saves[int(key)].path))
        except (GameError, NoData, OSError) as exc:
            store.conn.close()
            self.notify(str(exc), severity="error")
            return
        self.app.push_screen(SeasonHub(league))

    def action_delete(self) -> None:
        menu = self.query_one("#saves", OptionList)
        if menu.highlighted is None or menu.highlighted < 3:
            return
        info = self.saves[menu.highlighted - 3]

        def remove() -> None:
            info.path.unlink(missing_ok=True)
            self.reload()

        self.pit_app.confirm(f"Delete the season save '{info.path.stem}'? This cannot be undone.", remove)


class NewSeason(PitWallScreen):
    BINDINGS = [Binding("escape", "back", "Back")]

    def __init__(self, store: Store, replay: bool) -> None:
        super().__init__()
        self.store = store
        self.replay = replay

    def compose(self) -> ComposeResult:
        yield TitleBar("REPLAY A SEASON" if self.replay else "PROJECT THE COMING SEASON", "ENTER to begin")
        yield Form(self._rows(), id="form", label_width=14)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#form").focus()

    def _rows(self) -> list[Choice]:
        if not self.replay:
            latest = self.store.seasons()[-1]
            return [self._teams(latest)]
        years: list[tuple[Any, str]] = [(y, str(y)) for y in reversed(self.store.seasons()[1:])]
        hint = (
            "From 2019 the model only knows what was known then. Older seasons use a model trained on later years too."
        )
        first = Choice("year", "Season", years, hint=hint)
        return [first, self._rounds(first.value), self._teams(first.value)]

    def _teams(self, season: int) -> Choice:
        names = self.store.teams()
        ids = sorted({e.team for e in self.store.events(season, season)[-1].entrants}, key=lambda t: names[t][0])
        options: list[tuple[Any, str]] = [(t, names[t][0]) for t in ids]
        return Choice("team", "Your team", options, hint="The pit wall you can take over in any race.")

    def _rounds(self, season: int) -> Choice:
        options: list[tuple[Any, str]] = [(e.round, f"{e.round}. {e.name}") for e in self.store.events(season, season)]
        return Choice("round", "Start at", options, hint="Everything before this race keeps its real result.")

    def on_form_changed(self, event: Form.Changed) -> None:
        if event.choice.key == "year":
            form = event.form
            form.set_choices([form["year"], self._rounds(event.choice.value), self._teams(event.choice.value)])

    def on_form_submitted(self, event: Form.Submitted) -> None:
        v = event.form.values()
        try:
            if self.replay:
                league = League.replay(self.store, v["year"], v["round"], v["team"], free_name(f"{v['year']} replay"))
            else:
                league = League.projection(
                    self.store, v["team"], free_name(f"{self.store.seasons()[-1] + 1} projection")
                )
        except (GameError, NoData) as exc:
            self.notify(str(exc), severity="error")
            return
        self.app.pop_screen()
        self.app.push_screen(SeasonHub(league))

    def action_back(self) -> None:
        self.store.conn.close()
        self.app.pop_screen()


# -- pages of the hub ---------------------------------------------------------------------------------------


def odds_chart(
    game: SavedSeason, names: list[str], label: Callable[[str], str], p: Palette, width: int, height: int = 8
) -> Text:
    """Title odds by round as a braille line chart, one letter per driver at the right edge."""
    points = sorted(game.odds, key=lambda o: o.after)
    if len(points) < 2 or not names:
        return Text(" The chart starts after the next race.\n", style=p.dim)
    cols = max(12, width - 14)
    colors = (p.accent, p.zone, p.best, p.good, p.bad)
    bits = [[0] * cols for _ in range(height)]
    ink = [[p.dim] * cols for _ in range(height)]
    dots = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
    first, last = points[0].after, points[-1].after
    ends: dict[int, list[tuple[str, str]]] = {}
    for name, color in zip(names, colors, strict=False):
        xy = [
            (
                (o.after - first) * (cols * 2 - 1) // max(last - first, 1),
                round((1 - o.drivers.get(name, 0.0)) * (height * 4 - 1)),
            )
            for o in points
        ]
        for (x0, y0), (x1, y1) in pairwise(xy):
            steps = max(x1 - x0, abs(y1 - y0), 1)
            for s in range(steps + 1):
                x, y = x0 + (x1 - x0) * s // steps, y0 + (y1 - y0) * s // steps
                bits[y // 4][x // 2] |= dots[y % 4][x % 2]
                ink[y // 4][x // 2] = color
        ends.setdefault(xy[-1][1] // 4, []).append((label(name), color))
    out = Text(no_wrap=True)
    for r in range(height):
        out.append("100%" if r == 0 else "  0%" if r == height - 1 else "    ", style=p.dim)
        out.append(" ")
        for c in range(cols):
            out.append(chr(0x2800 + bits[r][c]) if bits[r][c] else " ", style=ink[r][c])
        for name, color in ends.get(r, [])[:2]:
            out.append(f" {name}", style=f"bold {color}")
        out.append("\n")
    out.append(f"     round {first}{' ' * max(1, cols - 16)}round {last}\n", style=p.dim)
    return out


class SeasonHub(PitWallScreen):
    """Between races: what has happened, what is likely, and what next."""

    BINDINGS = [
        Binding("escape", "leave", "Save and exit"),
        Binding("x", "export", "Export CSV + HTML"),
        Binding("f", "fast", "Quick-sim the rest"),
    ]

    def __init__(self, league: League) -> None:
        super().__init__()
        self.league = league
        self.odds: SeasonOdds | None = None
        self.computing = False

    @property
    def game(self) -> SavedSeason:
        return self.league.game

    def compose(self) -> ComposeResult:
        yield TitleBar(f"SEASON HUB  {self.game.name}")
        with Horizontal(classes="row"):
            with Vertical(id="hq-left"):
                yield Static("", id="hq-cash")
                yield OptionList(id="hq-menu")
            yield Sheet(self._page, id="hq-page")
        yield Footer()

    def on_mount(self) -> None:
        self.refresh_menu()
        self.recompute()

    def on_screen_resume(self) -> None:
        self.refresh_menu()

    def on_unmount(self) -> None:
        self.league.store.conn.close()

    # -- odds in the background --------------------------------------------------------------
    def recompute(self) -> None:
        """Run the Monte Carlo off the UI thread, then store and show the result."""
        self.computing = True
        job = self.league.project_job(SIMS)
        after = len(self.game.played)

        def work() -> None:
            result = job()
            if self.is_mounted:
                self.app.call_from_thread(self._ready, result, after)

        self.run_worker(work, thread=True, exclusive=True, group="odds", exit_on_error=False)

    def _ready(self, result: SeasonOdds, after: int) -> None:
        if after != len(self.game.played):
            return  # another race has been run meanwhile; its own job is on the way
        self.computing = False
        self.odds = result
        self.league.store_odds(result)
        self.store()
        self.query_one("#hq-page", Sheet).redraw()

    def store(self) -> None:
        try:
            save_season(self.game)
        except OSError as exc:
            self.notify(f"Season not saved: {exc}", severity="error")

    # -- menu ----------------------------------------------------------------------------------
    def refresh_menu(self) -> None:
        g = self.game
        menu = self.query_one("#hq-menu", OptionList)
        keep = menu.highlighted or 0
        menu.clear_options()
        go = "► Next season" if g.over else f"► Race {g.round}: go"
        items = [("go", go), ("odds", "Title odds"), ("standings", "Standings"), ("calendar", "Calendar")]
        items += [("last", "Last race"), ("whatif", "What if…"), ("records", "Records")]
        if self.league.real:
            items.append(("reality", "Versus reality"))
        items += [("model", "The model"), ("exit", "Save and exit")]
        for key, label in items:
            menu.add_option(Option(label, id=key, disabled=key == "last" and not g.played))
        menu.highlighted = min(keep, menu.option_count - 1)
        menu.focus()
        team = self.league.names.team(g.team) if g.team else "no team"
        text = f" {g.season}: {len(g.played)}/{len(g.calendar)} races\n {team}"
        self.query_one("#hq-cash", Static).update(Text(text, style=self.palette.accent))
        self.query_one("#hq-page", Sheet).redraw()

    def _key(self) -> str:
        menu = self.query_one("#hq-menu", OptionList)
        if menu.highlighted is None or not menu.option_count:
            return "go"
        return str(menu.get_option_at_index(menu.highlighted).id)

    def on_option_list_option_highlighted(self) -> None:
        self.query_one("#hq-page", Sheet).show(self._page)

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        key = str(event.option.id)
        if key == "exit":
            self.action_leave()
        elif key == "whatif":
            self.app.push_screen(WhatIf(self))
        elif key == "model":
            self.app.push_screen(ModelScreen())
        elif key == "go" and self.game.over:
            self.league.next_season()
            self.odds = None
            self.store()
            self.refresh_menu()
            self.recompute()
            self.notify(f"Welcome to {self.game.season}. Move drivers under What if… before round 1.")
        elif key == "go":
            self.app.push_screen(RaceCard(self))
        else:
            self.query_one("#hq-page").focus()

    def action_leave(self) -> None:
        self.store()
        self.app.pop_screen()

    def action_fast(self) -> None:
        if self.game.over:
            return

        def rest() -> None:
            while not self.game.over:
                self.league.quick()
            self.store()
            self.refresh_menu()
            self.recompute()

        self.pit_app.confirm(f"Quick-sim the remaining {len(self.game.calendar) - len(self.game.played)} races?", rest)

    def action_export(self) -> None:
        from ..f1.report import export_season

        if self.odds is None or self.computing:
            self.notify("The odds are still being worked out.")
            return
        try:
            paths = export_season(self.league, self.odds, user_dir() / "exports")
        except OSError as exc:
            self.notify(f"Export failed: {exc}", severity="error")
            return
        self.notify(f"Saved {paths[0].name} and {paths[1].name} in {paths[0].parent}", timeout=8)

    # -- pages ---------------------------------------------------------------------------------
    def _page(self, width: int) -> Text:
        pages = {
            "standings": self._standings, "calendar": self._calendar, "last": self._last, "records": self._records,
            "reality": self._reality,
        }  # fmt: skip
        return pages.get(self._key(), self._odds)(width)

    def _odds(self, width: int) -> Text:
        p, g, names = self.palette, self.game, self.league.names
        out = Text()
        if g.over:
            champion = self.league.standings()[0]
            out.append("★ ", style=p.accent)
            out.append(names.driver(champion.id), style=f"bold {p.best}")
            out.append(f" is the {g.season} champion.\n", style=p.fg)
        else:
            item = g.calendar[g.round - 1]
            place = self.league.store.circuits().get(item.circuit, (item.circuit, "", ""))[0]
            out.append(f"Next: {item.name}{' (sprint weekend)' if item.sprint else ''}\n", style=f"bold {p.fg}")
            out.append(f"{place}, {item.date}\n", style=p.dim)
        if not self.league.models.honest:
            out.append(" This season is older than the walk-forward models: these odds use hindsight.\n", style=p.warn)
        if self.odds is None:
            out.append("\n Simulating 10,000 seasons…", style=p.dim)
            return out
        busy = "  updating…" if self.computing else ""
        out.append_text(head(f"DRIVERS' TITLE, {SIMS:,} seasons{busy}", p, width))
        expected = self.odds.expected()
        team = dict(zip(self.odds.drivers, self.odds.driver_team, strict=True))
        title = self.odds.title()
        room = max(6, width - 40)
        for d in sorted(title, key=lambda d: (-title[d], -expected[d]))[:7]:
            out.append("▌", style=team_color(lineage(team[d])))
            out.append(fit(names.driver(d), 19), style=f"bold {p.accent}" if team[d] == g.team else p.fg)
            out.append_text(bar(title[d], room, p.zone, p.panel))
            out.append(f" {percent(title[d])} {expected[d]:>4.0f} pts\n", style=p.fg)
        out.append_text(head("CONSTRUCTORS' TITLE", p, width))
        teams = self.odds.team_title()
        team_expected = self.odds.team_expected()
        for t in sorted(teams, key=lambda t: (-teams[t], -team_expected[t]))[:4]:
            out.append("▌", style=team_color(lineage(t)))
            out.append(fit(names.team(t), 19), style=f"bold {p.accent}" if t == g.team else p.fg)
            out.append_text(bar(teams[t], room, p.zone, p.panel))
            out.append(f" {percent(teams[t])} {team_expected[t]:>4.0f} pts\n", style=p.fg)
        out.append_text(head("HOW THE ODDS MOVED", p, width))
        top = sorted(title, key=lambda d: (-title[d], -expected[d]))[:4]
        out.append_text(odds_chart(g, top, names.code, p, width))
        return out

    def _standings(self, width: int) -> Text:
        p, g, names = self.palette, self.game, self.league.names
        team = {s.driver: s.team for s in g.seats}
        out = head("DRIVERS                      PTS WINS PODIUMS", p, width)
        for n, s in enumerate(self.league.standings(), 1):
            mine = team.get(s.id) == g.team and g.team is not None
            out.append(f"{'►' if mine else ' '}{n:>2} ", style=p.dim)
            out.append("▌", style=team_color(lineage(team.get(s.id, ""))))
            out.append(fit(names.driver(s.id), 22), style=f"bold {p.accent}" if mine else p.fg)
            out.append(f"{s.points:>6g}{s.wins:>5}{s.podiums:>8}\n", style=p.fg)
        out.append("\n")
        out.append_text(head("CONSTRUCTORS", p, width))
        for n, s in enumerate(self.league.standings("teams"), 1):
            mine = s.id == g.team
            out.append(f"{'►' if mine else ' '}{n:>2} ", style=p.dim)
            out.append("▌", style=team_color(lineage(s.id)))
            out.append(fit(names.team(s.id), 22), style=f"bold {p.accent}" if mine else p.fg)
            out.append(f"{s.points:>6g}{s.wins:>5}{s.podiums:>8}\n", style=p.fg)
        return out

    def _calendar(self, width: int) -> Text:
        p, g, names = self.palette, self.game, self.league.names
        favourite = {}
        if self.odds is not None:
            for r in self.odds.races:
                i = int(np.argmax(r.win))
                favourite[r.event.round] = f"{names.code(r.drivers[i])} {float(r.win[i]):.0%}"
        out = head(f"{g.season} CALENDAR", p, width)
        for n, item in enumerate(g.calendar, 1):
            now = n == g.round
            out.append(f"{'►' if now else ' '}{n:>2} ", style=p.accent)
            out.append(fit(item.name + (" (S)" if item.sprint else ""), 28), style=f"bold {p.fg}" if now else p.fg)
            if n <= len(g.played):
                played = g.played[n - 1]
                winner = min(played.lines, key=lambda x: x.position)
                out.append(f" {names.code(winner.driver)} won ({played.how})", style=p.dim)
            elif n in favourite:
                out.append(f" favourite {favourite[n]}", style=p.zone)
            out.append("\n")
        out.append(" (S) sprint weekend", style=p.dim)
        return out

    def _last(self, width: int) -> Text:
        if not self.game.played:
            return Text("No race yet.", style=self.palette.dim)
        return result_text(self.league, self.game.played[-1], self.palette, width)

    def _records(self, width: int) -> Text:
        p, g, names = self.palette, self.game, self.league.names
        out = Text()
        if g.past:
            out.append_text(head("CHAMPIONS OF THIS SAVE", p, width))
            for past in g.past:
                out.append(
                    f" {past.season}  {names.driver(past.champion)} / {names.team(past.team_champion)}\n", style=p.fg
                )
            out.append("\n")
        rows = self.league.records()
        out.append_text(head("RECORDS              TITLES WINS PODIUMS    PTS", p, width))
        for d, titles, wins, podiums, points in rows[:12]:
            out.append(f" {fit(names.driver(d), 21)}", style=f"bold {p.fg}")
            out.append(f"{titles:>5}{wins:>5}{podiums:>8}{points:>7g}\n", style=p.fg)
        out.append("\n")
        out.append_text(head("TEAM-MATES, HEAD TO HEAD      RACE   QUALIFYING", p, width))
        by_team: dict[str, list[str]] = {}
        for s in g.seats:
            by_team.setdefault(s.team, []).append(s.driver)
        for t in sorted(by_team, key=names.team):
            if len(by_team[t]) == 2:
                a, b = by_team[t]
                h = self.league.head_to_head(a, b)
                out.append(f" {fit(names.team(t), 17)}", style=p.dim)
                out.append(
                    f"{names.code(a)} v {names.code(b)}   {h[0]:>2}-{h[1]:<2}   {h[2]:>2}-{h[3]:<2}\n", style=p.fg
                )
        return out

    def _reality(self, width: int) -> Text:
        p, g, names = self.palette, self.game, self.league.names
        ours = self.league.standings()
        real = self.league.real_table()
        place = {d: i for i, (d, _, _) in enumerate(real, 1)}
        real_points = {d: points for d, points, _ in real}
        out = head(f"{'YOUR SEASON':<27}PTS   REALLY (full season)", p, width)
        for n, s in enumerate(ours, 1):
            then = place.get(s.id)
            out.append(f" {n:>2} {fit(names.driver(s.id), 21)}{s.points:>5g}   ", style=p.fg)
            if then is None:
                out.append("-\n", style=p.dim)
                continue
            move = then - n
            arrow = f"▲{move}" if move > 0 else f"▼{-move}" if move < 0 else "="
            out.append(f"P{then:<3}{real_points[s.id]:>5g} ", style=p.dim)
            out.append(f" {arrow}\n", style=p.good if move > 0 else p.bad if move < 0 else p.dim)
        if not g.over:
            out.append(
                "\n Your points stop at the last race you ran; the real ones cover the whole season.", style=p.dim
            )
        return out


# -- one race --------------------------------------------------------------------------------------------------


def result_text(league: League, played: Played, p: Palette, width: int) -> Text:
    """Result against prediction, with the surprises."""
    names, g = league.names, league.game
    rules = rules_for(g.season, len(g.played), len(g.calendar))
    out = head(f"{played.item.name.upper()}   ({played.how})", p, width)
    out.append("  P  DRIVER              PTS  GRID  EXPECTED  WIN CHANCE\n", style=p.dim)
    for x in sorted(played.lines, key=lambda x: x.position):
        mine = x.team == g.team
        points = rules.race_points(x.classified, x.fastest_lap)
        out.append(f"{'►' if mine else ' '}{x.position:>2} ", style=p.dim)
        out.append("▌", style=team_color(lineage(x.team)))
        out.append(fit(names.driver(x.driver), 18), style=f"bold {p.accent}" if mine else p.fg)
        out.append(f"{points:>5g}  P{x.grid or 'L':<4}", style=p.fg)
        out.append(f"P{played.expected.get(x.driver, 0):<8.1f}", style=p.dim)
        out.append(f"{percent(played.win.get(x.driver, 0.0))}", style=p.dim)
        if x.outcome != "finished":
            out.append(f"  {x.outcome}", style=p.bad)
        elif x.fastest_lap:
            out.append("  fastest lap", style=p.best)
        out.append("\n")
    if played.expected:
        out.append("\n")
        out.append_text(head("BIGGEST SURPRISES", p, width))
        for d, expected, actual in surprises(played):
            up = actual < expected
            out.append(f" {names.driver(d)}: expected about P{expected:.0f}, finished ", style=p.fg)
            out.append(f"P{actual} {'▲' if up else '▼'}\n", style=p.good if up else p.bad)
    if played.my_points is not None and played.my_expected is not None and g.team:
        out.append("\n")
        out.append_text(head(f"{names.team(g.team).upper()}", p, width))
        diff = played.my_points - played.my_expected
        out.append(f" Scored {played.my_points:g}, the model expected {played.my_expected:.1f} ", style=p.fg)
        out.append(f"({diff:+.1f})\n", style=p.good if diff >= 0 else p.bad)
        if played.ai_points is not None:
            calls = played.my_points - played.ai_points
            out.append(f" The same race with an AI on your pit wall: {played.ai_points:g} points. ", style=p.fg)
            out.append(f"Your calls: {calls:+g}\n", style=f"bold {p.good if calls >= 0 else p.bad}")
    if len(g.odds) >= 2:
        before, after = sorted(g.odds, key=lambda o: o.after)[-2:]
        moved = sorted(after.drivers, key=lambda d: -abs(after.drivers[d] - before.drivers.get(d, 0.0)))[:4]
        out.append("\n")
        out.append_text(head("TITLE ODDS, BEFORE → AFTER", p, width))
        for d in moved:
            a, b = before.drivers.get(d, 0.0), after.drivers[d]
            out.append(f" {fit(names.driver(d), 20)}{percent(a)} → {percent(b)} ", style=p.fg)
            out.append(f"{(b - a) * 100:+.1f}\n", style=p.good if b >= a else p.bad)
        if g.team and g.team in after.teams:
            a, b = before.teams.get(g.team, 0.0), after.teams[g.team]
            out.append(f" {fit(names.team(g.team), 20)}{percent(a)} → {percent(b)} ", style=f"bold {p.accent}")
            out.append(f"{(b - a) * 100 + 0.0:+.1f} (constructors)\n", style=p.good if b >= a else p.bad)
    return out


class RaceCard(PitWallScreen):
    """The prediction for the next race and the ways to run it."""

    BINDINGS = [
        Binding("q,enter", "quick", "Quick sim"),
        Binding("w", "watch", "Watch"),
        Binding("p", "play", "Take the pit wall"),
        Binding("r", "real", "Real result"),
        Binding("l", "length", "Distance"),
        Binding("escape", "app.pop_screen", "Back"),
    ]

    def __init__(self, hub: SeasonHub) -> None:
        super().__init__()
        self.hub = hub
        self.league = hub.league
        self.weekend = hub.league.weekend()
        self.distance = 1.0

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        return not (action == "real" and self.league.game.round not in self.league.real)

    def compose(self) -> ComposeResult:
        g = self.league.game
        yield TitleBar(
            f"ROUND {g.round}  {self.weekend.event.name}", "real grid" if self.weekend.real_grid else "simulated grid"
        )
        yield Sheet(self._draw, id="sheet")
        yield Footer()

    def _draw(self, width: int) -> Text:
        p, g, names, w = self.palette, self.league.game, self.league.names, self.weekend
        chances = w.chances()
        team = {e.driver: e.team for e in w.event.entrants}
        grid = {e.driver: e.grid or 0 for e in w.event.entrants}
        out = head("PREDICTION               GRID   WIN  PODIUM  POINTS  RETIRE", p, width)
        order = sorted(chances, key=lambda d: (-chances[d][0], chances[d][4]))
        shown = order[:10] + [d for d in order[10:] if team[d] == g.team and g.team]
        for d in shown:
            win, podium, points, dnf, _ = chances[d]
            mine = team[d] == g.team
            out.append("►" if mine else " ", style=p.accent)
            out.append("▌", style=team_color(lineage(team[d])))
            out.append(fit(names.driver(d), 22), style=f"bold {p.accent}" if mine else p.fg)
            out.append(f"{f'P{grid[d]}' if grid[d] else 'PIT':>5} ", style=p.dim)
            out.append(f"{percent(win)}  {percent(podium)}   {percent(points)}  ", style=p.fg)
            out.append(f"{percent(dnf)}", style=p.bad if dnf > 0.18 else p.dim)
            out.append("\n")
        if w.event.sprint:
            top = sorted((e for e in w.event.entrants if e.sprint_position), key=lambda e: e.sprint_position or 99)[:3]
            sprint = ", ".join(names.driver(e.driver) for e in top)
            out.append(f"\n Sprint: {sprint}\n", style=p.accent)
        if g.team:
            out.append(f"\n {names.team(g.team)} should score {w.expected_points(g.team):.1f} points.\n", style=p.fg)
        out.append(f" Race distance when watching: {self.distance:.0%} (L changes it). ", style=p.dim)
        if self.distance < 1:
            out.append("Short races are a little more random than the odds.", style=p.dim)
        return out

    def action_length(self) -> None:
        options = [1.0, 0.5, 0.25]
        self.distance = options[(options.index(self.distance) + 1) % len(options)]
        self.query_one("#sheet", Sheet).redraw()

    def _finish(self, run: Callable[[], object]) -> None:
        run()
        self.hub.store()
        self.app.pop_screen()
        self.hub.recompute()
        self.app.push_screen(AfterRace(self.hub))

    def action_quick(self) -> None:
        self._finish(self.league.quick)

    def action_real(self) -> None:
        self._finish(self.league.reality)

    def action_watch(self) -> None:
        self._engine(False)

    def action_play(self) -> None:
        self._engine(True)

    def _engine(self, play: bool) -> None:
        g, app = self.league.game, self.pit_app
        try:
            config = self.league.config(play, self.distance, max(0.3, self.settings_skill()))
        except GameError as exc:
            self.notify(str(exc), severity="warning")
            return
        ours = [i for i, e in enumerate(config.entries) if e.team_id == g.team] or [0, 1]
        session = RaceSession(Race(config), [ours], note="" if play else "WATCHING")

        def done(race: Race) -> None:
            app.record_race(race, "season", stats=False)
            app.show_report(race, ours, lambda: self._finish(lambda: self.league.record_race(race, play)))

        session.on_done = done
        app.start_race(session)

    def settings_skill(self) -> float:
        from ..settings import DIFFICULTIES

        return DIFFICULTIES[self.settings.difficulty]


class AfterRace(PitWallScreen):
    """Result against prediction; the odds section fills in when the simulation is done."""

    BINDINGS = [Binding("enter,escape", "app.pop_screen", "Back to the hub")]

    def __init__(self, hub: SeasonHub) -> None:
        super().__init__()
        self.hub = hub
        self.shown = False

    def compose(self) -> ComposeResult:
        yield TitleBar("AFTER THE RACE")
        yield Sheet(self._draw, id="sheet")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#sheet").focus()
        self.set_interval(0.25, self._poll)

    def _poll(self) -> None:
        if not self.shown and not self.hub.computing:
            self.shown = True
            self.query_one("#sheet", Sheet).redraw()

    def _draw(self, width: int) -> Text:
        league, p = self.hub.league, self.palette
        out = result_text(league, league.game.played[-1], p, width)
        if self.hub.computing:
            out.append("\n Recalculating the title odds…", style=p.dim)
        else:
            title = league.game.odds[-1].drivers
            out.append("\n")
            top = sorted(title, key=lambda d: -title[d])[:4]
            out.append_text(odds_chart(league.game, top, league.names.code, p, width))
        return out


# -- what if -----------------------------------------------------------------------------------------------------


class WhatIf(PitWallScreen):
    """Move drivers, change strength and reliability, or edit everything as JSON."""

    BINDINGS = [
        Binding("left", "strength(-0.25)", "← → strength"),
        Binding("right", "strength(0.25)", "Stronger", show=False),
        Binding("minus", "risk(-0.25)", "- + retirements"),
        Binding("plus,equals_sign", "risk(0.25)", "More", show=False),
        Binding("s", "swap", "Swap"),
        Binding("h", "hire", "Next reserve"),
        Binding("e", "write", "Write JSON"),
        Binding("i", "read", "Read JSON"),
        Binding("escape", "done", "Done"),
    ]

    def __init__(self, hub: SeasonHub) -> None:
        super().__init__()
        self.hub = hub
        self.league = hub.league
        self.marked: str | None = None
        active = {s.driver for s in self.league.game.seats}
        recent = self.league.history.drivers
        newest = sorted((d for d in recent if d not in active), key=lambda d: -self.league.names.drivers[d][2])
        born = {k: v.born for k, v in self.league.store.drivers().items()}
        self.reserves = sorted(newest, key=lambda d: born.get(d, ""), reverse=True)[:40]
        self.changed = False

    def compose(self) -> ComposeResult:
        yield TitleBar("WHAT IF…")
        yield OptionList(id="items")
        yield Static("", id="detail")
        yield Footer()

    def on_mount(self) -> None:
        self.reload()

    def _rows(self) -> list[tuple[str, Text]]:
        g, names, p = self.league.game, self.league.names, self.palette
        out = []
        teams = sorted({s.team for s in g.seats}, key=names.team)

        def tail(key: str) -> str:
            strength, risk = g.strength.get(key, 0.0), g.reliability.get(key, 1.0)
            return f"  strength {strength:+.2f}   retirements x{risk:.2f}"

        for t in teams:
            text = Text(no_wrap=True)
            text.append(fit(names.team(t), 24), style="bold")
            text.append(
                tail(lineage(t)), style="" if lineage(t) in g.strength or lineage(t) in g.reliability else p.dim
            )
            out.append((f"team:{t}", text))
            for s in (s for s in g.seats if s.team == t):
                text = Text(no_wrap=True)
                text.append(f"{' ⇄' if s.driver == self.marked else '  '} {fit(names.driver(s.driver), 21)}")
                text.append(tail(s.driver), style="" if s.driver in g.strength or s.driver in g.reliability else p.dim)
                out.append((f"driver:{s.driver}", text))
        return out

    def reload(self) -> None:
        menu = self.query_one("#items", OptionList)
        keep = menu.highlighted or 0
        menu.clear_options()
        for key, text in self._rows():
            menu.add_option(Option(text, id=key))
        menu.highlighted = min(keep, menu.option_count - 1)
        menu.focus()
        note = "One strength point is a big step: roughly the gap between the front row and the midfield.\n"
        note += "S on one driver, then S on another swaps their seats. JSON edits can also change the calendar."
        self.query_one("#detail", Static).update(Text(note, style=self.palette.dim))

    def _selected(self) -> tuple[str, str]:
        menu = self.query_one("#items", OptionList)
        kind, _, key = str(menu.get_option_at_index(menu.highlighted or 0).id).partition(":")
        return kind, key

    def _try(self, action: Callable[[], object]) -> None:
        try:
            action()
        except (GameError, OSError) as exc:
            self.notify(str(exc), severity="warning")
            return
        self.changed = True
        self.reload()

    def _tuned(self) -> str:
        kind, key = self._selected()
        return lineage(key) if kind == "team" else key

    def action_strength(self, step: float) -> None:
        key = self._tuned()
        self._try(lambda: self.league.tune(key, strength=self.league.game.strength.get(key, 0.0) + step))

    def action_risk(self, step: float) -> None:
        key = self._tuned()
        self._try(lambda: self.league.tune(key, reliability=self.league.game.reliability.get(key, 1.0) + step))

    def action_swap(self) -> None:
        kind, key = self._selected()
        if kind != "driver":
            self.notify("Pick a driver to swap.")
        elif self.marked is None or self.marked == key:
            self.marked = None if self.marked == key else key
            self.reload()
        else:
            other, self.marked = self.marked, None
            self._try(lambda: self.league.swap(other, key))

    def action_hire(self) -> None:
        kind, key = self._selected()
        if kind != "driver" or not self.reserves:
            self.notify("Pick a driver to replace.")
            return
        newcomer = self.reserves.pop(0)
        self.reserves.append(key)
        self._try(lambda: self.league.hire(key, newcomer))

    @property
    def _file(self) -> Any:
        return user_dir() / "seasons" / "lineup" / "lineup.json"

    def action_write(self) -> None:
        try:
            self.league.write_lineup(self._file)
        except OSError as exc:
            self.notify(str(exc), severity="error")
            return
        self.notify(f"Edit {self._file}, then press I", timeout=10)

    def action_read(self) -> None:
        self._try(lambda: self.league.apply_lineup(self._file))

    def action_done(self) -> None:
        self.app.pop_screen()
        if self.changed:
            self.hub.store()
            self.hub.recompute()


# -- the model ------------------------------------------------------------------------------------------------------


class ModelScreen(PitWallScreen):
    BINDINGS = [Binding("escape,q,enter", "app.pop_screen", "Back")]

    def compose(self) -> ComposeResult:
        yield TitleBar("HOW GOOD IS THE MODEL?", "walk-forward backtest")
        yield Sheet(self._draw, id="sheet")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#sheet").focus()

    def _draw(self, width: int) -> Text:
        p = self.palette
        data = load_report()
        if data is None:
            return Text("No backtest report yet: run `pitwall backtest`.", style=p.dim)
        n = data["race_day"]["StrengthNet"]["races"]
        out = Text(style=p.fg)
        out.append(f"Tested on {n} races from {data['seasons'][0]} to {data['seasons'][-1]}. ")
        out.append("Each was predicted by a model trained only on earlier seasons.\n\n")
        columns = (("winner_hit", "WINNER", True), ("top3", "TOP 3", True), ("spearman", "ORDER", True),
                   ("win_logloss", "WIN LL", False), ("podium_brier", "POD BRIER", False))  # fmt: skip
        for mode, label in (("race_day", "RACE DAY"), ("pre_weekend", "BEFORE THE WEEKEND")):
            scores = data[mode]
            best = {k: (max if up else min)(s[k] for s in scores.values()) for k, _, up in columns}
            out.append_text(head(fit(label, 20) + "".join(f"{c:>10}" for _, c, _ in columns), p, width))
            for name in sorted(scores, key=lambda x: scores[x]["win_logloss"]):
                ours = name == "StrengthNet"
                out.append(f" {name:<20}", style=f"bold {p.accent}" if ours else p.fg)
                for k, _, _ in columns:
                    v = scores[name][k]
                    text = f"{v:.0%}" if k in ("winner_hit", "top3") else f"{v:.3f}"
                    top = v == best[k]
                    out.append(f"{text + ('*' if top else ' '):>10}", style=p.best if top else p.dim)
                out.append("\n")
            out.append("\n")
        out.append(" * best. WINNER, TOP 3, ORDER: higher is better. LL and BRIER: lower is better.\n\n", style=p.dim)
        out.append_text(head("DO THE CHANCES MEAN WHAT THEY SAY?", p, width))
        for name, bins in data["calibration"].items():
            for predicted, happened, count in bins:
                out.append(f" {name:<7} said {predicted:>4.0%} ", style=p.fg)
                out.append_text(bar(predicted, 12, p.dim, p.panel))
                out.append(f" happened {happened:>4.0%} ", style=p.fg)
                out.append_text(bar(happened, 12, p.zone, p.panel))
                out.append(f" {count:>5} cars\n", style=p.dim)
            out.append("\n")
        out.append_text(head("WHOLE SEASONS FROM ROUND ZERO", p, width))
        for s in data["season_level"]:
            out.append(f" {s['season']}  drivers {s['drivers']:.2f}  teams {s['teams']:.2f}   ", style=p.fg)
            out.append(
                f"champion {s['champion'].replace('_', ' ').title()}: given {s['champion_probability']:.1%}\n",
                style=p.dim,
            )
        out.append("\n Rank correlation with the real final table; 1.00 would be perfect.", style=p.dim)
        return out
