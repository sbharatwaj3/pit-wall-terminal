"""Exports: race results and season standings as CSV, plus a self-contained HTML report."""

from __future__ import annotations

import csv
import io
from html import escape
from pathlib import Path

from ..career.models import Career
from ..career.season import driver_standings, team_standings
from ..settings import write_atomic
from ..sim.engine import Race
from ..sim.loader import user_dir
from ..sim.models import MAJOR_EVENTS, fmt_time
from ..story import describe

TYRE_COLORS = {"soft": "#e5484d", "medium": "#e0b400", "hard": "#9aa4b2", "inter": "#30a46c", "wet": "#3e63dd"}


def export_dir() -> Path:
    return user_dir() / "exports"


def _safe(value: object) -> object:
    """Defuse text that a spreadsheet would run as a formula."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _csv(rows: list[list[object]]) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows([[_safe(v) for v in row] for row in rows])
    return out.getvalue()


def race_csv(race: Race) -> str:
    rows: list[list[object]] = [
        ["position", "driver", "code", "team", "grid", "laps", "time_s", "best_lap_s", "stops", "status", "points"]
    ]
    for r in race.classification():
        time = f"{r.time:.3f}" if r.time is not None else ""
        best = f"{r.best_lap:.3f}" if r.best_lap is not None else ""
        rows.append([r.position, r.driver, r.code, r.team, r.grid, r.laps, time, best, r.stops, r.status, r.points])
    return _csv(rows)


def standings_csv(career: Career) -> str:
    drivers = {d.id: d for d in career.drivers}
    teams = {t.id: t.name for t in career.teams}
    rows: list[list[object]] = [["championship", "position", "name", "team", "points", "wins", "podiums"]]
    for n, s in enumerate(driver_standings(career), 1):
        if s.id in drivers:
            d = drivers[s.id]
            rows.append(["drivers", n, d.name, teams.get(d.team, ""), s.points, s.wins, s.podiums])
    for n, s in enumerate(team_standings(career), 1):
        rows.append(["teams", n, teams[s.id], "", s.points, s.wins, s.podiums])
    return _csv(rows)


STYLE = """
body{font:15px/1.5 system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;
background:#fbfaf7;color:#1f2933}
h1{margin-bottom:0}h2{margin-top:2rem}p.sub{color:#667080;margin-top:0}
table{border-collapse:collapse;width:100%}th,td{padding:.3rem .6rem;text-align:left;border-bottom:1px solid #e2ded3}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.chip{display:inline-block;width:.6rem;height:1rem;margin-right:.4rem;vertical-align:middle}
svg{width:100%;height:auto;background:#fff;border:1px solid #e2ded3}
"""


def _lap_chart(race: Race) -> str:
    laps, n = race.config.laps, len(race.cars)
    width, row = 900, 20
    step = (width - 110) / laps
    parts = [f'<svg viewBox="0 0 {width} {n * row + 20}" role="img" aria-label="Lap chart: position by lap">']
    for car in race.cars:
        places = [car.index + 1, *car.positions]
        pts = " ".join(f"{50 + lap * step:.1f},{p * row:.0f}" for lap, p in enumerate(places))
        color = escape(car.entry.color)
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        parts.append(f'<text x="6" y="{places[0] * row + 4}" font-size="12">{escape(car.entry.code)}</text>')
    for r in race.classification():
        parts.append(
            f'<text x="{width - 52}" y="{r.position * row + 4}" font-size="12">{r.position} {escape(r.code)}</text>'
        )
    return "".join([*parts, "</svg>"])


def _tyre_chart(race: Race) -> str:
    laps = race.config.laps
    width, row = 900, 20
    step = (width - 60) / laps
    rows = race.classification()
    parts = [f'<svg viewBox="0 0 {width} {len(rows) * row + 6}" role="img" aria-label="Tyre strategies">']
    for n, r in enumerate(rows):
        used = race.cars[r.car].compounds
        parts.append(f'<text x="6" y="{n * row + 17}" font-size="12">{escape(r.code)}</text>')
        start = 0
        stops = {s.lap for s in race.cars[r.car].stops}
        for lap in range(1, len(used) + 1):
            if lap == len(used) or used[lap] is not used[start] or lap in stops:
                x, w = 50 + start * step, (lap - start) * step - 1
                name = used[start].value
                parts.append(
                    f'<rect x="{x:.1f}" y="{n * row + 4}" width="{w:.1f}" height="16" fill="{TYRE_COLORS[name]}"/>'
                )
                parts.append(
                    f'<text x="{x + 4:.1f}" y="{n * row + 16}" font-size="11" fill="#fff">{name[0].upper()}</text>'
                )
                start = lap
    return "".join([*parts, "</svg>"])


def race_html(race: Race) -> str:
    """One file, no scripts, no external resources."""
    title = escape(f"{race.config.title or 'Race'}: {race.track.name}")
    body = [
        f"<h1>{escape(race.track.name)}</h1><p class='sub'>{title}, "
        f"{race.config.laps} laps, seed {race.config.seed}</p>"
    ]
    body.append("<h2>Result</h2><table><tr><th class=n>Pos</th><th>Driver</th><th>Team</th><th class=n>Grid</th>")
    body.append("<th class=n>Stops</th><th>Time</th><th class=n>Best lap</th><th class=n>Points</th></tr>")
    for r in race.classification():
        gap = r.gap if r.status == "Finished" else f"Retired: {r.status}"
        body.append(
            f"<tr><td class=n>{r.position}</td><td><span class=chip style='background:{escape(r.color)}'></span>"
            f"{escape(r.driver)}</td><td>{escape(r.team)}</td><td class=n>{r.grid}</td><td class=n>{r.stops}</td>"
            f"<td>{escape(gap)}</td><td class=n>{fmt_time(r.best_lap)}</td><td class=n>{r.points:g}</td></tr>"
        )
    body.append(
        f"</table><h2>Lap chart</h2>{_lap_chart(race)}<h2>Tyres</h2>{_tyre_chart(race)}<h2>Key moments</h2><ul>"
    )
    for e in race.events:
        text = describe(race, e) if e.kind in MAJOR_EVENTS else ""
        if text:
            body.append(f"<li>Lap {e.lap}: {escape(text)}</li>")
    body.append("</ul>")
    return _page(title, "".join(body))


def standings_html(career: Career) -> str:
    drivers = {d.id: d for d in career.drivers}
    teams = {t.id: t for t in career.teams}
    body = [f"<h1>Season {career.season}</h1><p class='sub'>{escape(career.name)}, after {career.round} races</p>"]
    body.append(
        "<h2>Drivers</h2><table><tr><th class=n>Pos</th><th>Driver</th><th>Team</th><th class=n>Points</th></tr>"
    )
    for n, s in enumerate(driver_standings(career), 1):
        if s.id in drivers:
            d = drivers[s.id]
            team = escape(teams[d.team].name) if d.team else ""
            body.append(
                f"<tr><td class=n>{n}</td><td>{escape(d.name)}</td><td>{team}</td><td class=n>{s.points:g}</td></tr>"
            )
    body.append("</table><h2>Teams</h2><table><tr><th class=n>Pos</th><th>Team</th><th class=n>Points</th></tr>")
    for n, s in enumerate(team_standings(career), 1):
        body.append(f"<tr><td class=n>{n}</td><td>{escape(teams[s.id].name)}</td><td class=n>{s.points:g}</td></tr>")
    return _page(f"Season {career.season} standings", "".join([*body, "</table>"]))


def _page(title: str, body: str) -> str:
    return (
        f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>{escape(title)}</title>"
        f"<meta name=viewport content='width=device-width'><style>{STYLE}</style></head><body>{body}</body></html>\n"
    )


def export_race(race: Race, folder: Path | None = None) -> list[Path]:
    """Write CSV and HTML; returns the paths."""
    folder = folder or export_dir()
    stem = f"race-{race.track.id}-{race.config.seed}"
    paths = [folder / f"{stem}.csv", folder / f"{stem}.html"]
    write_atomic(paths[0], race_csv(race))
    write_atomic(paths[1], race_html(race))
    return paths


def export_standings(career: Career, folder: Path | None = None) -> list[Path]:
    folder = folder or export_dir()
    slug = "".join(ch if ch.isalnum() else "-" for ch in career.name.lower())[:40]
    stem = f"standings-{slug}-s{career.season}"
    paths = [folder / f"{stem}.csv", folder / f"{stem}.html"]
    write_atomic(paths[0], standings_csv(career))
    write_atomic(paths[1], standings_html(career))
    return paths
