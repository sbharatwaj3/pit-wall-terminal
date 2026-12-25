"""Backtest and season reports: terminal tables, JSON, CSV, SVG charts and one HTML page."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from html import escape
from pathlib import Path
from typing import Any

from ..settings import write_atomic
from ..stats.export import _csv, _page
from .backtest import Backtest
from .game import League
from .seasonsim import SeasonOdds

COLUMNS = (
    ("winner_hit", "Winner", True), ("top3", "Top 3", True), ("spearman", "Spearman", True),
    ("order_loss", "Order loss", False), ("win_logloss", "Win LL", False), ("win_brier", "Win Brier", False),
    ("podium_logloss", "Pod LL", False), ("podium_brier", "Pod Brier", False),
)  # fmt: skip


def report_data(b: Backtest) -> dict[str, Any]:
    return asdict(b)


def table(scores: dict[str, dict[str, float]]) -> str:
    """Models as rows; the best value in each column is starred."""
    best = {k: (max if up else min)(s[k] for s in scores.values()) for k, _, up in COLUMNS}
    lines = [f"{'':<19}" + "".join(f"{label:>11}" for _, label, _ in COLUMNS)]
    for name in sorted(scores, key=lambda n: scores[n]["win_logloss"]):
        cells = "".join(f"{scores[name][k]:>10.3f}{'*' if scores[name][k] == best[k] else ' '}" for k, _, _ in COLUMNS)
        lines.append(f"{name:<19}{cells}")
    return "\n".join(lines)


def verdict(data: dict[str, Any]) -> list[str]:
    """Plain statements about StrengthNet against its rivals, including where it loses."""
    out = []
    ours = data["race_day"]["StrengthNet"]
    for rival in ("Grid order", "Driver + team Elo", "Gradient boosting"):
        if rival not in data["race_day"]:
            continue
        theirs = data["race_day"][rival]
        parts = []
        for metric, label in (("spearman", "rank correlation"), ("win_logloss", "winner log loss")):
            gain, lo, hi = data["significance"][f"{metric} vs {rival} (race day)"]
            sure = "clearly" if lo > 0 else "clearly worse" if hi < 0 else "not conclusively"
            which = "better" if gain > 0 else "worse"
            parts.append(f"{label} {which} by {abs(gain):.3f} ({sure}; 95% {lo:+.3f} to {hi:+.3f})")
        hits = f"picks the winner {ours['winner_hit']:.0%} v {theirs['winner_hit']:.0%}"
        out.append(f"StrengthNet v {rival}: {'; '.join(parts)}; {hits}.")
    return out


def text_report(data: dict[str, Any]) -> str:
    seasons = data["seasons"]
    n = data["race_day"]["StrengthNet"]["races"]
    out = [f"WALK-FORWARD BACKTEST {seasons[0]}-{seasons[-1]}, {n} races", "", "Race day (starting grid known)"]
    out += [table(data["race_day"]), "", "Before the weekend (no grid)", table(data["pre_weekend"]), ""]
    out += ["* best in column. Winner, Top 3, Spearman: higher is better. Losses and Brier: lower is better.", ""]
    out += verdict(data) + [""]
    out.append(
        f"Retirement log loss {data['dnf_logloss']:.4f}, always guessing the average {data['dnf_logloss_base']:.4f}"
    )
    out += ["", "Calibration (predicted -> happened, cars)"]
    for name, bins in data["calibration"].items():
        out.append(f"  {name:<7}" + "  ".join(f"{p:.0%}->{o:.0%} ({c})" for p, o, c in bins))
    out += ["", "Whole seasons, projected before round 1 (rank correlation with the final table)"]
    out.append(f"{'':<8}{'drivers':>9}{'last yr':>9}{'teams':>9}{'last yr':>9}   favourite / champion (chance given)")
    for s in data["season_level"]:
        out.append(
            f"{s['season']:<8}{s['drivers']:>9.2f}{s['drivers_last_year']:>9.2f}"
            f"{s['teams']:>9.2f}{s['teams_last_year']:>9.2f}"
            f"   {s['favourite']} / {s['champion']} ({s['champion_probability']:.1%})"
        )
    return "\n".join(out)


def calibration_svg(bins: Sequence[Sequence[float]], title: str) -> str:
    """Reliability diagram: points on the diagonal mean honest probabilities."""
    size, pad = 320, 44
    span = size - 2 * pad
    top = max(0.2, *(max(b[0], b[1]) for b in bins)) * 1.08

    def at(p: float, o: float) -> tuple[float, float]:
        return pad + p / top * span, size - pad - o / top * span

    dots, path = [], []
    for p, o, n in bins:
        x, y = at(p, o)
        path.append(f"{x:.1f},{y:.1f}")
        radius = 3 + min(9.0, float(n) ** 0.5 / 5)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="#0b7285" fill-opacity=".75"/>')
    (x0, y0), (x1, y1) = at(0, 0), at(top, top)
    ticks = "".join(
        f'<text x="{at(t * top, 0)[0]:.0f}" y="{size - pad + 16}" text-anchor="middle">{t * top:.0%}</text>'
        f'<text x="{pad - 6}" y="{at(0, t * top)[1] + 4:.0f}" text-anchor="end">{t * top:.0%}</text>'
        for t in (0, 0.5, 1)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" font-family="sans-serif" font-size="11" '
        f'role="img" aria-label="{escape(title)}"><rect width="{size}" height="{size}" fill="#fff"/>'
        f'<text x="{size / 2}" y="20" text-anchor="middle" font-size="13">{escape(title)}</text>'
        f'<line x1="{x0:.0f}" y1="{y0:.0f}" x2="{x1:.0f}" y2="{y1:.0f}" stroke="#aaa" stroke-dasharray="4 4"/>{ticks}'
        f'<polyline points="{" ".join(path)}" fill="none" stroke="#0b7285" stroke-width="1.5"/>{"".join(dots)}'
        f'<text x="{size / 2}" y="{size - 8}" text-anchor="middle">predicted chance</text>'
        f'<text x="12" y="{size / 2}" text-anchor="middle" transform="rotate(-90 12 {size / 2})">'
        "how often it happened</text></svg>"
    )


def write_backtest(data: dict[str, Any], folder: Path) -> list[Path]:
    """Text, JSON, CSV and calibration charts."""
    rows: list[list[object]] = [["mode", "model", "races", *[k for k, _, _ in COLUMNS]]]
    for mode in ("race_day", "pre_weekend"):
        for name, s in data[mode].items():
            rows.append([mode, name, s["races"], *[round(s[k], 5) for k, _, _ in COLUMNS]])
    files = {
        "backtest.txt": text_report(data) + "\n",
        "backtest.json": json.dumps(data, indent=1),
        "backtest.csv": _csv(rows),
        **{
            f"calibration_{k}.svg": calibration_svg(v, f"{k.upper()} calibration")
            for k, v in data["calibration"].items()
        },
    }
    for name, content in files.items():
        write_atomic(folder / name, content)
    return [folder / name for name in files]


# -- seasons ----------------------------------------------------------------------------------------------


def season_csv(league: League, odds: SeasonOdds) -> str:
    """One row per driver: current points, projection and the chance of every championship place."""
    now = {s.id: s for s in league.standings()}
    spread = odds.position_table()
    places = [f"p{i + 1}" for i in range(spread.shape[1])]
    head = ["driver", "team", "points_now", "wins_now", "expected_points", "title_chance"]
    rows: list[list[object]] = [[*head, *places]]
    expected, title = odds.expected(), odds.title()
    for i in sorted(range(len(odds.drivers)), key=lambda i: -expected[odds.drivers[i]]):
        d = odds.drivers[i]
        s = now.get(d)
        rows.append(
            [
                league.names.driver(d), league.names.team(odds.driver_team[i]),
                s.points if s else 0, s.wins if s else 0,
                round(expected[d], 1), round(title[d], 4), *[round(float(x), 4) for x in spread[i]],
            ]
        )  # fmt: skip
    return _csv(rows)


def _bars(items: list[tuple[str, float]], color: str) -> str:
    out = ["<table>"]
    for name, p in items:
        bar = f"<div style='background:{color};height:.8rem;width:{max(p * 100, 0.4):.1f}%'></div>"
        out.append(f"<tr><td style='width:14rem'>{escape(name)}</td><td>{bar}</td><td class=n>{p:.1%}</td></tr>")
    return "".join([*out, "</table>"])


def odds_svg(league: League, names: Sequence[str]) -> str:
    """Title odds after each round."""
    points = league.game.odds
    if len(points) < 2:
        return ""
    width, height, pad = 900, 320, 40
    last = max(len(league.game.calendar), 1)
    colors = ("#c21f1f", "#0b7285", "#946200", "#7c3aed", "#1b7f3b", "#3b4654")
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Title odds by round" font-size="12">']
    for t in (0, 0.25, 0.5, 0.75, 1):
        y = height - pad - t * (height - 2 * pad)
        parts.append(f'<line x1="{pad}" y1="{y}" x2="{width - 150}" y2="{y}" stroke="#e2ded3"/>')
        parts.append(f'<text x="{pad - 6}" y="{y + 4}" text-anchor="end">{t:.0%}</text>')
    for name, color in zip(names, colors, strict=False):
        across = [pad + o.after / last * (width - 190) for o in points]
        up = [height - pad - o.drivers.get(name, 0.0) * (height - 2 * pad) for o in points]
        line = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(across, up, strict=True))
        parts.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    for i, (name, color) in enumerate(zip(names, colors, strict=False)):
        parts.append(
            f'<text x="{width - 140}" y="{pad + 18 * i}" fill="{color}">{escape(league.names.driver(name))}</text>'
        )
    return "".join([*parts, "</svg>"])


def season_html(league: League, odds: SeasonOdds) -> str:
    g, names = league.game, league.names
    title = sorted(odds.title().items(), key=lambda kv: -kv[1])
    teams = sorted(odds.team_title().items(), key=lambda kv: -kv[1])
    expected = odds.expected()
    body = [
        f"<h1>{escape(g.name)}</h1><p class='sub'>Season {g.season}, "
        f"after {len(g.played)} of {len(g.calendar)} rounds, "
    ]
    body.append(f"{len(odds.driver_points):,} simulated seasons</p><h2>Drivers' title</h2>")
    body.append(_bars([(names.driver(d), p) for d, p in title[:8]], "#b3401f"))
    body.append("<h2>Constructors' title</h2>")
    body.append(_bars([(names.team(t), p) for t, p in teams[:6]], "#0b7285"))
    chart = odds_svg(league, [d for d, _ in title[:6]])
    if chart:
        body.append(f"<h2>How the odds moved</h2>{chart}")
    body.append(
        "<h2>Projection</h2><table><tr><th>Driver</th><th>Team</th><th class=n>Now</th><th class=n>Expected</th></tr>"
    )
    now = {s.id: s.points for s in league.standings()}
    team_of = dict(zip(odds.drivers, odds.driver_team, strict=True))
    for d in sorted(expected, key=lambda d: -expected[d]):
        body.append(
            f"<tr><td>{escape(names.driver(d))}</td><td>{escape(names.team(team_of[d]))}</td>"
            f"<td class=n>{now.get(d, 0):g}</td><td class=n>{expected[d]:.0f}</td></tr>"
        )
    body.append("</table>")
    if odds.races:
        body.append("<h2>Races to come</h2><table><tr><th>Race</th><th>Most likely winners</th></tr>")
        for r in odds.races:
            top = sorted(zip(r.drivers, r.win.tolist(), strict=True), key=lambda x: -x[1])[:3]
            who = ", ".join(f"{escape(names.driver(d))} {p:.0%}" for d, p in top)
            body.append(f"<tr><td>{escape(r.event.name)}</td><td>{who}</td></tr>")
        body.append("</table>")
    body.append("<p class='sub'>Data: Jolpica-F1 API (Ergast). Simulated odds, not betting advice.</p>")
    return _page(f"{g.name}: season projection", "".join(body))


def export_season(league: League, odds: SeasonOdds, folder: Path) -> list[Path]:
    slug = "".join(ch if ch.isalnum() else "-" for ch in league.game.name.lower())[:40]
    stem = f"season-{slug}-r{len(league.game.played)}"
    paths = [folder / f"{stem}.csv", folder / f"{stem}.html"]
    write_atomic(paths[0], season_csv(league, odds))
    write_atomic(paths[1], season_html(league, odds))
    return paths
