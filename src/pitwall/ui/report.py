"""Post-race charts, drawn as Rich text."""

from __future__ import annotations

from collections.abc import Callable

from rich.text import Text

from ..sim.engine import Race
from ..sim.models import MAJOR_EVENTS, EventKind, Status, fmt_time
from ..sim.tyres import SPECS
from ..story import describe
from .palette import Palette
from .render import fit

Page = Callable[[Race, Palette, int, set[int]], Text]


def _heading(text: str, p: Palette, width: int) -> Text:
    return Text().append(fit(f" {text}", width) + "\n", style=f"bold {p.fg} on {p.panel}")


def _ink(p: Palette, mine: bool, color: str) -> str:
    return f"bold {p.accent}" if mine else color


def results(race: Race, p: Palette, width: int, mine: set[int]) -> Text:
    out = _heading("POS CAR  DRIVER                GRID STOP TIME/GAP       BEST      PTS", p, width)
    for r in race.classification():
        style = f"{p.fg} on {p.select}" if r.car in mine else p.fg
        row = Text(style=style)
        row.append(f"{'►' if r.car in mine else ' '}{r.position:>2} ", style="bold")
        row.append("▌", style=r.color)
        row.append(f"{r.code}  {fit(r.driver, 21)} {r.grid:>3}  {r.stops:>3}  ")
        row.append(fit(r.gap if r.status == "Finished" else r.status, 13), style="" if r.time else p.dim)
        fast = race.fastest is not None and race.fastest[1] == r.car
        row.append(f" {fmt_time(r.best_lap):>9}{'*' if fast else ' '}", style=p.best if fast else p.dim)
        row.append(f" {r.points:>3.0f}", style=f"bold {p.good}" if r.points else p.dim)
        row.append(" " * max(0, width - row.cell_len))
        out.append_text(row)
        out.append("\n")
    out.append(" * fastest lap of the race", style=p.dim)
    return out


def lap_chart(race: Race, p: Palette, width: int, mine: set[int]) -> Text:
    """Position of every car on every lap, as coloured lines."""
    n = len(race.cars)
    cols = max(20, width - 12)
    laps = race.config.laps
    bits = [[0] * cols for _ in range(n)]
    ink: list[list[str]] = [[p.dim] * cols for _ in range(n)]
    dots = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))
    order = sorted(race.cars, key=lambda c: c.index in mine)
    for car in order:
        track = [car.index + 1, *car.positions]
        for lap in range(len(track) - 1):
            x0 = lap * (cols * 2 - 1) // laps
            x1 = (lap + 1) * (cols * 2 - 1) // laps
            y0, y1 = (track[lap] - 1) * 4 + 1, (track[lap + 1] - 1) * 4 + 1
            steps = max(x1 - x0, abs(y1 - y0), 1)
            for s in range(steps + 1):
                x, y = x0 + (x1 - x0) * s // steps, y0 + (y1 - y0) * s // steps
                bits[y // 4][x // 2] |= dots[y % 4][x % 2]
                ink[y // 4][x // 2] = p.accent if car.index in mine else car.entry.color
    final = {r.position: r for r in race.classification()}
    out = _heading(f"LAP CHART   grid → lap {laps}   (your cars in the accent colour)", p, width)
    for y in range(n):
        start = race.cars[y]
        out.append(f"{start.entry.code}{'►' if y in mine else ' '}", style=_ink(p, y in mine, start.entry.color))
        for x in range(cols):
            out.append(chr(0x2800 + bits[y][x]) if bits[y][x] else " ", style=ink[y][x])
        end = final[y + 1]
        out.append(f"{'►' if end.car in mine else ' '}{y + 1:>2} {end.code}", style=_ink(p, end.car in mine, end.color))
        out.append("\n")
    return out


def strategies(race: Race, p: Palette, width: int, mine: set[int]) -> Text:
    """One row of blocks per car: colour and letter show the compound on each lap."""
    cols = max(20, width - 14)
    laps = race.config.laps
    out = _heading("TYRE STRATEGIES   S soft  M medium  H hard  I inter  W wet", p, width)
    for r in race.classification():
        car = race.cars[r.car]
        out.append(f"{r.position:>2} {r.code} ", style=f"bold {p.accent}" if r.car in mine else p.fg)
        previous = None
        changes = {s.lap for s in car.stops}
        for x in range(cols):
            lap = x * laps // cols
            if lap >= len(car.compounds):
                out.append("·", style=p.dim)
                continue
            compound = car.compounds[lap]
            before = (x - 1) * laps // cols if x else -1
            fresh = previous is None or any(before < c <= lap for c in changes)
            color = p.tyre(compound)
            if fresh:
                out.append(SPECS[compound].letter, style=f"bold {p.bg} on {color}")
            else:
                out.append(SPECS[compound].letter.lower() if p.symbols else "▇", style=color)
            previous = compound
        out.append(f"  {r.stops} st" if r.status == "Finished" else "  OUT", style=p.dim)
        out.append("\n")
    return out


def fastest_laps(race: Race, p: Palette, width: int, mine: set[int]) -> Text:
    out = _heading("FASTEST LAPS", p, width)
    cars = sorted((c for c in race.cars if c.lap_times), key=lambda c: c.best_lap)
    if not cars:
        return out
    top = cars[0].best_lap
    room = max(8, width - 48)
    worst = max(cars[-1].best_lap - top, 0.1)
    for n, car in enumerate(cars, 1):
        lap = car.lap_times.index(car.best_lap)
        delta = car.best_lap - top
        out.append(f"{n:>3} ", style=p.dim)
        out.append(f"{car.entry.code}  ", style=f"bold {p.accent}" if car.index in mine else car.entry.color)
        out.append(f"{fmt_time(car.best_lap)}  +{delta:5.3f}  lap {lap + 1:>2} ", style=p.best if n == 1 else p.fg)
        out.append(SPECS[car.compounds[lap]].letter, style=f"bold {p.tyre(car.compounds[lap])}")
        out.append(" " + "█" * int(delta / worst * room) + "\n", style=p.zone)
    return out


def position_changes(race: Race, p: Palette, width: int, mine: set[int]) -> Text:
    out = _heading("PLACES GAINED AND LOST", p, width)
    rows = sorted(race.classification(), key=lambda r: r.position - r.grid)
    half = max(8, (width - 30) // 2)
    for r in rows:
        moved = r.grid - r.position
        size = min(half, abs(moved) * half // 19 + (1 if moved else 0))
        out.append(f"{r.code} ", style=f"bold {p.accent}" if r.car in mine else p.fg)
        out.append(f"P{r.grid:<2}→ P{r.position:<2} ")
        out.append(" " * (half - size) + ("◀" + "█" * (size - 1) if moved < 0 else ""), style=p.bad)
        out.append("│", style=p.dim)
        out.append(("█" * (size - 1) + "▶" if moved > 0 else "") + " " * (half - size), style=p.good)
        out.append(f" {moved:+d}" if moved else "  =")
        out.append(" (retired)\n" if r.status != "Finished" else "\n", style=p.dim)
    return out


def key_moments(race: Race, p: Palette, width: int, mine: set[int]) -> Text:
    out = _heading("KEY MOMENTS", p, width)
    shown = 0
    for e in race.events:
        relevant = e.kind in MAJOR_EVENTS or (
            e.car in mine and e.kind in (EventKind.OVERTAKE, EventKind.PIT_IN, EventKind.PUNCTURE, EventKind.DAMAGE)
        )
        if not relevant:
            continue
        text = describe(race, e)
        if not text:
            continue
        ours = e.car in mine or e.other in mine
        out.append(f" L{e.lap:<3}", style=p.accent)
        out.append(fit(text, width - 6) + "\n", style=f"bold {p.fg}" if ours else p.dim)
        shown += 1
    if not shown:
        out.append(" A quiet afternoon.", style=p.dim)
    return out


def race_facts(race: Race, p: Palette, width: int, mine: set[int]) -> Text:
    """Race summary numbers."""
    out = _heading("RACE FACTS", p, width)
    leaders: dict[str, int] = {}
    for lap in range(race.config.laps):
        for car in race.cars:
            if lap < len(car.positions) and car.positions[lap] == 1:
                leaders[car.entry.code] = leaders.get(car.entry.code, 0) + 1
    retired = [c for c in race.cars if c.status is Status.OUT]
    stops = [(s.stationary, c.entry.code, s.lap) for c in race.cars for s in c.stops if s.stationary > 0]
    facts = [
        ("On-track passes", str(race.passes)),
        ("Lead changes", str(sum(e.kind is EventKind.LEAD for e in race.events))),
        ("Laps led", ", ".join(f"{k} {v}" for k, v in sorted(leaders.items(), key=lambda kv: -kv[1]))),
        ("Neutralisations", str(race.neutralised)),
        ("Retirements", ", ".join(f"{c.entry.code} ({c.out_reason})" for c in retired) or "none"),
        ("Pit stops", str(len(stops))),
    ]
    if stops:
        best = min(stops)
        facts.append(("Quickest stop", f"{best[1]} {best[0]:.2f}s on lap {best[2]}"))
        worst = max(stops)
        facts.append(("Slowest stop", f"{worst[1]} {worst[0]:.2f}s on lap {worst[2]}"))
    facts.append(("Seed", str(race.config.seed)))
    for name, value in facts:
        out.append(f" {name:<18}", style=p.dim)
        out.append(f"{value}\n", style=p.fg)
    return out


PAGES: list[tuple[str, Page]] = [
    ("Result", results),
    ("Lap chart", lap_chart),
    ("Tyres", strategies),
    ("Fast laps", fastest_laps),
    ("Places", position_changes),
    ("Moments", key_moments),
    ("Facts", race_facts),
]

__all__ = ["PAGES"]
