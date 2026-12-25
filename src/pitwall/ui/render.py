"""Pure drawing functions: race state in, Rich ``Text`` out. No Textual, no side effects."""

from __future__ import annotations

import textwrap
from collections.abc import Sequence
from functools import lru_cache

from rich.style import Style
from rich.text import Text

from ..settings import Settings
from ..sim.engine import Race
from ..sim.fuel import EngineMode, FuelMode
from ..sim.models import Car, Flag, Instruction, Status, fmt_time
from ..sim.predictor import Forecast
from ..sim.track import SAMPLES, Track, in_zone
from ..sim.tyres import CLIFF, SPECS
from ..story import Message
from .palette import Palette

SPARKS = "▁▂▃▄▅▆▇█"
EIGHTHS = " ▏▎▍▌▋▊▉█"


def fit(text: str, width: int) -> str:
    """Pad or trim to exactly ``width`` cells (all our glyphs are single width)."""
    if len(text) <= width:
        return text.ljust(width)
    return text[: max(0, width - 1)] + "…" if width > 0 else ""


def bar(value: float, width: int, color: str, back: str) -> Text:
    """Smooth horizontal bar with eighth-block resolution."""
    value = min(1.0, max(0.0, value))
    cells = value * width
    full = int(cells)
    text = "█" * full
    if full < width:
        text += EIGHTHS[int((cells - full) * 8)]
    return Text(text.ljust(width), style=f"{color} on {back}")


def spark(values: Sequence[float], width: int) -> str:
    """Sparkline of the last ``width`` values; taller = larger."""
    data = list(values)[-width:]
    if not data:
        return " " * width
    low, high = min(data), max(data)
    span = max(high - low, 1e-6)
    return "".join(SPARKS[min(7, int((v - low) / span * 7.99))] for v in data).rjust(width)


def gap_text(value: float) -> str:
    return f"+{value:.1f}" if value < 99.95 else f"+{value:.0f}"


def flag_label(race: Race, p: Palette) -> tuple[str, str]:
    """(text, colour) for the current race status."""
    if race.flag is Flag.GREEN and any(race.time < t for t in race.yellow):
        sectors = "".join(str(i + 1) for i, t in enumerate(race.yellow) if race.time < t)
        return f"YELLOW S{sectors}", p.warn
    return {
        Flag.GREEN: ("GREEN", p.good),
        Flag.VSC: ("VIRTUAL SC", p.warn),
        Flag.SC: ("SAFETY CAR", p.warn),
        Flag.RED: ("RED FLAG", p.bad),
        Flag.CHEQUERED: ("FINISH", p.fg),
    }[race.flag]


# -- header ----------------------------------------------------------------------------------


def header(race: Race, p: Palette, s: Settings, width: int, speed: int, paused: bool, note: str = "") -> Text:
    label, color = flag_label(race, p)
    w = race.weather
    rain = max(w.rain(w.now, i) for i in range(3))
    sky = "HEAVY RAIN" if rain > 0.55 else "RAIN" if rain > 0.02 else "DAMP" if w.is_wet else "DRY"
    left = Text(style=f"{p.fg} on {p.panel}")
    left.append(f" LAP {race.current_lap()}/{race.config.laps} ", style=f"bold {p.bg} on {p.accent}")
    left.append(f" {label} ", style=f"bold {p.bg} on {color}")
    left.append(f" {race.track.name if width >= 100 else race.track.spec.location}", style="bold")
    right = Text(style=f"{p.fg} on {p.panel}")
    if note:
        right.append(f"{note}  ", style=p.accent)
    right.append(sky, style=p.wet if sky != "DRY" else p.fg)
    right.append(f" {s.temp(w.current_track_temp())}  ")
    right.append(" PAUSED " if paused else f" {speed}x ", style=f"bold {p.bg} on {p.warn if paused else p.zone}")
    room = width - right.cell_len
    left.truncate(max(0, room), overflow="ellipsis")
    left.append(" " * max(0, room - left.cell_len))
    left.append_text(right)
    return left


# -- timing tower ----------------------------------------------------------------------------


def _car_note(race: Race, car: Car) -> str:
    if car.status is Status.OUT:
        return "OUT"
    if car.status is Status.PIT:
        return "PIT"
    if car.status is Status.HELD:
        return "RED"
    if car.status is Status.FINISHED:
        return "FIN"
    if car.pending:
        return f"{sum(car.pending):.0f}s"
    if car.damage > 0.3:
        return "DMG"
    return ""


def tower(race: Race, p: Palette, width: int, height: int, mine: dict[int, str], selected: int | None) -> Text:
    """Live timing. ``mine`` maps the human-run cars to their A/B/C/D badge."""
    wide = width >= 58
    out = Text(no_wrap=True)
    head = f"{' P':<4}{'CAR':<5}{'GAP':>6} {'INT':>6} {'TYR':<4}S"
    if wide:
        head += f"{'LAST LAP':>13}{'BEST LAP':>11}  +/-"
    out.append(fit(head, width) + "\n", style=f"bold {p.dim} on {p.panel}")
    leader_lap = race.cars[race.ranking()[0]].lap
    fastest = race.fastest[1] if race.fastest else None
    rows = list(enumerate(race.gaps(), 1))
    if len(rows) > height - 1 > 0:  # not enough room: never hide the player's own cars
        spare = [r for r in rows[height - 1 :] if r[1][0] in mine]
        rows = rows[: height - 1 - len(spare)] + spare
    for pos, (i, gap, interval) in rows:
        car = race.cars[i]
        base = f"{p.fg} on {p.select}" if i in mine else p.fg
        out_of_race = car.status is Status.OUT
        if out_of_race:
            base = f"{p.dim} on {p.select}" if i in mine else p.dim
        row = Text(style=base)
        badge = mine.get(i, " ")
        row.append(f"{pos:>2}", style="bold" if pos <= 3 and not out_of_race else "")
        row.append("►" if i == selected else " ", style=p.accent)
        row.append("▌", style=car.entry.color)
        row.append(f"{car.entry.code}", style="bold" if i in mine else "")
        row.append(f"{badge} ", style=f"bold {p.accent}")
        laps_down = leader_lap - car.lap
        behind_lap = gap > race.track.base_lap and laps_down > 0
        if out_of_race:
            row.append(f"{'':>6} {'':>6} ")
        elif pos == 1:
            row.append(f"{'LEADER':>6} {'':>6} ", style="bold")
        else:
            row.append(f"{f'+{laps_down}L' if behind_lap else gap_text(gap):>6} ")
            close = interval < 1.0 and race.flag is Flag.GREEN and car.status is Status.RUNNING
            row.append(f"{gap_text(interval):>6}", style=f"bold {p.good}" if close else "")
            row.append("‹" if close else " ", style=p.good)
        tyre = car.tyre
        row.append(f"{p.tyre_letter(tyre.compound)}", style=f"bold {p.tyre(tyre.compound)}")
        row.append(f"{int(tyre.laps):>2}", style=p.bad if tyre.wear > CLIFF else "")
        row.append("!" if tyre.wear > CLIFF else " ", style=p.bad)
        row.append(f"{len(car.stops)}")
        note = _car_note(race, car)
        row.append(f" {note:<3}", style=f"bold {p.warn if note != 'OUT' else p.dim}")
        if wide:
            last = car.last_lap
            style = ""
            if last is not None and last <= car.best_lap:
                style = f"bold {p.best}" if fastest == i else p.good
            row.append(f"{fmt_time(last):>9}", style=style)
            star = "*" if fastest == i else " "
            row.append(f"  {fmt_time(car.best_lap):>9}{star}", style=p.best if fastest == i else p.dim)
            moved = i + 1 - pos
            arrow = f"▲{moved}" if moved > 0 else f"▼{-moved}" if moved < 0 else "="
            row.append(f" {arrow:>3}", style=p.good if moved > 0 else p.bad if moved < 0 else p.dim)
        if width >= 84:
            row.append(f"  {car.entry.driver} ({car.entry.team})", style=p.dim)
        row.truncate(width)
        row.append(" " * max(0, width - row.cell_len))
        out.append_text(row)
        out.append("\n")
    out.right_crop(1)
    return out


# -- track map -------------------------------------------------------------------------------

_DOTS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


@lru_cache(maxsize=32)
def _layout(track: Track, cols: int, rows: int) -> tuple[list[tuple[int, int]], tuple[float, float, float, float]]:
    """Braille-dot coordinates of every track sample, fitted to the area."""
    w, h = cols * 2, rows * 4
    x0, y0, x1, y1 = track.bounds
    sx = (w - 5) / (x1 - x0)
    sy = (h - 3) / (y1 - y0)
    scale_y = min(sy, sx * 1.15)
    scale_x = min(sx, scale_y * 1.5)
    ox = (w - scale_x * (x1 - x0)) / 2
    oy = (h - scale_y * (y1 - y0)) / 2
    dots = [
        (int((float(x) - x0) * scale_x + ox), int((float(y) - y0) * scale_y + oy))
        for x, y in zip(track.xs, track.ys, strict=True)
    ]
    return dots, (scale_x, scale_y, ox - x0 * scale_x, oy - y0 * scale_y)


def track_map(race: Race | None, track: Track, p: Palette, cols: int, rows: int, mine: dict[int, str]) -> Text:
    """Braille circuit with a marker per car. Works without a race (track previews)."""
    if cols < 8 or rows < 3:
        return Text("")
    dots, (sx, sy, dx, dy) = _layout(track, cols, rows)
    cells = [[0] * cols for _ in range(rows)]
    colors: list[list[str]] = [[p.track] * cols for _ in range(rows)]
    yellow = [race is not None and race.time < t for t in race.yellow] if race else [False] * 3
    s1, s2 = track.spec.sector_splits
    flag_color = (
        p.bad if race and race.flag is Flag.RED else p.warn if race and race.flag in (Flag.SC, Flag.VSC) else ""
    )
    for i in range(SAMPLES):
        x, y = dots[i]
        nx, ny = dots[(i + 1) % SAMPLES]
        steps = max(abs(nx - x), abs(ny - y), 1)
        frac = i / SAMPLES
        sector = 0 if frac < s1 else 1 if frac < s2 else 2
        color = flag_color or (p.warn if yellow[sector] else "")
        if not color and any(in_zone(z.start, z.end, frac) for z in track.spec.overtake_zones):
            color = p.zone
        for k in range(steps):
            px, py = x + (nx - x) * k // steps, y + (ny - y) * k // steps
            c, r = px // 2, py // 4
            if 0 <= c < cols and 0 <= r < rows:
                cells[r][c] |= _DOTS[py % 4][px % 2]
                if color:
                    colors[r][c] = color
    if p.symbols:  # zones and flagged sectors get a shape as well as a colour
        shape = "≈" if flag_color or any(yellow) else "="
        marked = {(r, c) for r in range(rows) for c in range(cols) if cells[r][c] and colors[r][c] != p.track}
    else:
        shape, marked = "", set()
    glyphs = [
        [shape if (r, c) in marked else chr(0x2800 + v) if v else " " for c, v in enumerate(row)]
        for r, row in enumerate(cells)
    ]
    styles = [[Style(color=c) for c in row] for row in colors]
    fx, fy = dots[0]
    if fy // 4 + 1 < rows:
        glyphs[fy // 4 + 1][fx // 2] = "▲"
        styles[fy // 4 + 1][fx // 2] = Style(color=p.dim)
    if race is not None:
        order = race.ranking()
        for i in sorted(order, key=lambda i: i in mine):
            car = race.cars[i]
            if car.status in (Status.OUT, Status.FINISHED):
                continue
            car_x, car_y = track.position(race.progress(car))
            c, r = int(car_x * sx + dx) // 2, int(car_y * sy + dy) // 4
            if not (0 <= c < cols and 0 <= r < rows):
                continue
            if i in mine:
                glyphs[r][c] = mine[i]
                styles[r][c] = Style(color=p.bg, bgcolor=p.accent, bold=True)
            else:
                place = order.index(i) + 1
                number = str(place) if place <= 9 else "o"
                glyphs[r][c] = number if p.symbols or place == 1 else "●"
                styles[r][c] = Style(color=car.entry.color, bold=True)
    out = Text(no_wrap=True)
    for r in range(rows):
        for c in range(cols):
            out.append(glyphs[r][c], styles[r][c])
        if r < rows - 1:
            out.append("\n")
    return out


# -- driver panel ----------------------------------------------------------------------------

ENGINE_LABEL = {EngineMode.PUSH: "PUSH", EngineMode.STANDARD: "STD", EngineMode.CONSERVE: "CONS"}
FUEL_LABEL = {FuelMode.RICH: "RICH", FuelMode.NORMAL: "NORM", FuelMode.SAVE: "SAVE"}
ORDER_LABEL = {
    Instruction.NEUTRAL: "NEUTRAL",
    Instruction.PUSH: "PUSH",
    Instruction.DEFEND: "DEFEND",
    Instruction.LET_BY: "LET BY",
}


def _temp_state(car: Car) -> str:
    spec = SPECS[car.tyre.compound]
    return "COLD" if car.tyre.temp < spec.lo else "HOT" if car.tyre.temp > spec.hi else "OK"


def driver_panel(
    race: Race,
    car: Car,
    badge: str,
    p: Palette,
    s: Settings,
    width: int,
    height: int,
    selected: bool,
    plan: str = "",
    tag: str = "",
) -> Text:
    """Everything about one of your cars. Needs 4 lines, uses more when it has them."""
    order = race.ranking()
    pos = order.index(car.index) + 1
    back = p.accent if selected else p.panel
    ink = p.bg if selected else p.fg
    lines: list[Text] = []

    title = Text(style=f"bold {ink} on {back}")
    moved = car.index + 1 - pos
    arrow = f"▲{moved}" if moved > 0 else f"▼{-moved}" if moved < 0 else "="
    name = car.entry.driver if width >= 40 else car.entry.code
    title.append(f" {badge} {name}  P{pos} {arrow}")
    state = _car_note(race, car)
    tail = state or ("AUTO" if car.index in race.auto else tag)
    if car.pit_request is not None:
        tail = f"BOX→{SPECS[car.pit_request].letter}"
    title.append(" " * max(1, width - title.cell_len - len(tail) - 1) + tail + " ")
    lines.append(title)

    if car.status is Status.OUT:
        lines.append(Text(f" Retired on lap {car.lap + 1}: {car.out_reason}", style=p.bad))
        lines += [Text("")] * (height - len(lines))
        return _stack(lines, width, height)

    tyre = car.tyre
    room = max(4, width - 30)
    row = Text(" ", style=p.fg)
    row.append(f"{SPECS[tyre.compound].letter}", style=f"bold {p.tyre(tyre.compound)}")
    row.append(f"{int(tyre.laps):>2}L wear ")
    row.append_text(bar(tyre.wear, room, p.level(tyre.wear, 0.55, CLIFF), p.panel))
    row.append(f"{min(tyre.wear, 9.99) * 100:>4.0f}% ")
    row.append(f"{s.temp(tyre.temp):>5} ")
    state = _temp_state(car)
    row.append(f"{state:<4}", style=p.good if state == "OK" else p.zone if state == "COLD" else p.bad)
    lines.append(row)

    left = race.config.laps - car.lap
    margin = race.laps_of_fuel(car) - left
    row = Text(" ", style=p.fg)
    row.append(f"Fuel {s.weight(car.fuel)} ")
    row.append(f"{margin:+.1f}L ", style=p.good if margin >= 0 else p.bad)
    cells = round(car.battery * 5)
    row.append("Bat ")
    row.append("▮" * cells + "▯" * (5 - cells), style=p.zone)
    row.append(" Eng ")
    row.append(ENGINE_LABEL[car.engine], style="bold")
    row.append(" ")
    row.append(FUEL_LABEL[car.fuel_mode], style="bold")
    lines.append(row)

    ahead, behind = race.neighbours(car.index)
    row = Text(" ", style=p.fg)
    row.append(ORDER_LABEL[car.instruction], style=f"bold {p.accent}")
    if ahead is not None:
        row.append(f"  ↑{ahead.entry.code} {race.gap_between(ahead, car):.1f}")
    if behind is not None:
        row.append(f"  ↓{behind.entry.code} {race.gap_between(car, behind):.1f}")
    trend = [t for t in car.lap_times if t < car.best_lap * 1.12]
    line = spark(trend, max(4, min(16, width - row.cell_len - 11))) if trend else ""
    row.append(f" {line} ", style=p.zone)
    row.append(fmt_time(car.last_lap), style=p.good if car.last_lap and car.last_lap <= car.best_lap else p.fg)
    lines.append(row)

    if height >= 6:
        grain = car.tyre.grain
        row = Text(" ", style=p.dim)
        row.append(f"Best {fmt_time(car.best_lap)}  Stops {len(car.stops)}  Warnings {car.warnings}/3  ")
        row.append(f"Graining {grain * 100:.0f}%", style=p.warn if grain > 0.25 else p.dim)
        lines.append(row)
    if height >= 7:
        used = " ".join(f"{s_.new.value} L{s_.lap}" for s_ in car.stops) or "no stops yet"
        lines.append(Text(f" Stints: {(car.stops[0].old if car.stops else tyre.compound).value} → {used}", style=p.dim))
    if height >= 8:
        dry = [c for c in car.used if c.is_dry]
        need = len(dry) < 2 and all(c.is_dry for c in car.used)
        need = need and race.two_compounds
        text = "Rule: second dry compound still needed" if need else "Rule: compound rule satisfied"
        if not race.two_compounds:
            text = "Rule: any tyres allowed in this race"
        lines.append(Text(f" {text}", style=p.warn if need else p.good))
    if height >= 9:
        lines.append(Text(f" Plan: {plan}" if plan else "", style=p.accent))
        if car.last_sectors:
            marks = "  ".join(f"S{i + 1} {t:.1f}" for i, t in enumerate(car.last_sectors))
            lines.append(Text(f" Last lap: {marks}", style=p.dim))
    return _stack(lines, width, height)


def notice(text: str, p: Palette, width: int, height: int) -> Text:
    """Word-wrapped message on a solid block of colour."""
    lines = [line for part in text.split("\n") for line in (textwrap.wrap(part, max(8, width - 2)) or [""])]
    lines = [*lines, *[""] * height][:height]
    return Text("\n".join(f" {line}".ljust(width) for line in lines), style=f"{p.bg} on {p.zone}", no_wrap=True)


def _stack(lines: list[Text], width: int, height: int) -> Text:
    out = Text(no_wrap=True)
    for i in range(height):
        line = lines[i].copy() if i < len(lines) else Text("")
        line.truncate(width, overflow="ellipsis")
        out.append_text(line)
        if i < height - 1:
            out.append("\n")
    return out


# -- information pages -------------------------------------------------------------------------


def predictor(forecasts: list[Forecast], p: Palette, code: str, width: int, height: int, busy: bool = False) -> Text:
    """Monte Carlo strategy comparison for one car."""
    lines = [Text(fit(f" STRATEGY {code}{' …' if busy else ''}", width), style=f"bold {p.fg} on {p.panel}")]
    if not forecasts:
        lines.append(Text(" Crunching numbers…" if busy else " Nothing left to plan.", style=p.dim))
        return _stack(lines, width, height)
    lines.append(Text(fit(" option    finish  range  pts  pod", width), style=p.dim))
    per_item = 2 if height >= 2 + 2 * len(forecasts) else 1
    for n, f in enumerate(forecasts):
        row = Text(style=p.fg)
        row.append("►" if n == 0 else " ", style=p.accent)
        row.append(f"{f.label:<9}", style="bold" if n == 0 else "")
        row.append(f" P{f.mean:<5.1f}", style=f"bold {p.good if n == 0 else p.fg}")
        row.append(f" {f.best:>2}-{f.worst:<2} ")
        row.append(f" {f.points * 100:>3.0f}% {f.podium * 100:>3.0f}%")
        if width >= 62:
            row.append(f"  {f.plan.describe()}", style=p.dim)
        lines.append(row)
        if per_item == 2 and width < 62:
            lines.append(Text(f"   {f.plan.describe()}", style=p.dim))
        elif per_item == 2:
            peak = max(f.histogram) or 1.0
            chart = "".join(SPARKS[min(7, int(h / peak * 7.99))] if h > 0.004 else "·" for h in f.histogram)
            lines.append(Text(f"   P1 {chart} P{len(f.histogram)}", style=p.zone))
    return _stack(lines, width, height)


def radio(messages: list[Message], p: Palette, width: int, height: int, title: bool = True) -> Text:
    """Newest message last. Long messages wrap."""
    lines: list[Text] = []
    for m in messages[-(height + 4) :]:
        who = p.accent if m.speaker == "ENG" else p.zone
        head = f"L{m.lap} {m.speaker}: "
        text = Text(style=p.fg if not m.urgent else f"bold {p.warn}")
        text.append(head, style=f"bold {who}")
        words, used, room = m.text.split(), len(head), width
        first = True
        for word in words:
            if used + len(word) + (0 if first else 1) > room:
                lines.append(text)
                text = Text("  ", style=p.fg if not m.urgent else f"bold {p.warn}")
                used, first = 2, True
            text.append(("" if first else " ") + word)
            used += len(word) + (0 if first else 1)
            first = False
        lines.append(text)
    body = height - 1 if title else height
    lines = lines[-body:]
    if title:
        lines.insert(0, Text(fit(" TEAM RADIO", width), style=f"bold {p.fg} on {p.panel}"))
    if len(lines) == (1 if title else 0):
        lines.append(Text(" Radio check… loud and clear.", style=p.dim))
    return _stack(lines, width, height)


def weather_panel(race: Race, p: Palette, s: Settings, width: int, height: int) -> Text:
    """Track wetness by sector plus the rain forecast."""
    w = race.weather
    lines = [Text(fit(" WEATHER", width), style=f"bold {p.fg} on {p.panel}")]
    lines.append(Text(f" Air {s.temp(w.air_temp)}   Track {s.temp(w.current_track_temp())}", style=p.fg))
    if height >= 8:
        for i in range(3):
            row = Text(f" S{i + 1} ", style=p.fg)
            rain = w.rain(w.now, i)
            row.append_text(bar(w.line[i], max(4, width - 26), p.wet, p.panel))
            row.append(f" line {w.line[i] * 100:>3.0f}% ")
            row.append("rain" if rain > 0.02 else "dry ", style=p.wet if rain > 0.02 else p.dim)
            lines.append(row)
    else:
        row = Text(" Water ", style=p.fg)
        for i in range(3):
            row.append(f"S{i + 1} {w.line[i] * 100:.0f}%{'☂' if w.rain(w.now, i) > 0.02 else ' '} ", style=p.wet)
        lines.append(row)
    points = w.forecast(race.precise_forecast and race.time - race.forecast_at < 600)
    shown = points[: max(3, min(len(points), (width - 9) // 5))]
    lines.append(
        Text(" min    " + "".join(f"{int(q.minutes):>+5}" if q.minutes else "  now" for q in shown), style=p.dim)
    )
    row = Text(" rain % ", style=p.fg)
    for q in shown:
        row.append(f"{q.chance * 100:>5.0f}", style=p.wet if q.chance > 0.5 else p.warn if q.chance > 0.2 else p.dim)
    lines.append(row)
    row = Text(" force  ", style=p.fg)
    for q in shown:
        word = "hvy" if q.intensity > 0.6 else "rain" if q.intensity > 0.3 else "lite" if q.intensity > 0.02 else "-"
        row.append(f"{word:>5}", style=p.dim)
    lines.append(row)
    fresh = race.precise_forecast and race.time - race.forecast_at < 600
    lines.append(Text(" Sharp radar picture" if fresh else " Rough forecast: request an update", style=p.dim))
    return _stack(lines, width, height)


def ticker(messages: list[Message], p: Palette, width: int) -> Text:
    """Commentary line: newest first, older ones trailing off to the right."""
    out = Text(style=f"{p.fg} on {p.panel}", no_wrap=True)
    out.append(" LIVE ", style=f"bold {p.bg} on {p.bad if p.dark else p.accent}")
    for n, m in enumerate(reversed(messages[-6:])):
        out.append(f" L{m.lap} ", style=p.accent)
        out.append(m.text, style="bold" if n == 0 else p.dim)
        out.append("  ·" if n < 5 else "", style=p.dim)
    out.truncate(width, overflow="ellipsis")
    out.append(" " * max(0, width - out.cell_len))
    return out
