"""Procedural circuits: random layouts, checked until one is fit to race on."""

from __future__ import annotations

import math
import random

import numpy as np

from .specs import ClimateSpec, LayoutSpec, TrackSpec, ZoneSpec
from .track import Track, self_intersections

STYLES = ("street", "fast", "mountain", "coastal", "forest", "desert")
PLACE_A = ("Amber", "Briar", "Cobalt", "Dusk", "Ember", "Fallow", "Gannet", "Harrow", "Juniper", "Larch", "Mistle",
           "Osprey", "Rook", "Sable", "Thistle", "Umber", "Wicker", "Yarrow")  # fmt: skip
PLACE_B = ("bank", "combe", "field", "gate", "haven", "mere", "moor", "reach", "ridge", "stead", "wick", "wold")
SUFFIX = {
    "street": "Street Circuit",
    "fast": "Speedway Park",
    "mountain": "Hill Circuit",
    "coastal": "Coast Ring",
    "forest": "Forest Circuit",
    "desert": "Sands Autodrome",
}
CORNERS = ("Kiln", "Orchard", "Ferryman", "Post Office", "Badger", "Old Pump", "Magpie", "Quarry", "Toll House",
           "Copper Beech", "Weir", "Signal Box", "Hayloft", "Lamplighter", "Sluice", "Dovecote")  # fmt: skip


class GenerationError(Exception):
    """No acceptable circuit was found."""


def problems(track: Track) -> list[str]:
    """Reasons a circuit is not raceable. Empty means it passed validation."""
    out = []
    if self_intersections(track.xs, track.ys, stride=2):
        out.append("the track crosses itself")
    if not 58 <= track.base_lap <= 118:
        out.append(f"lap time of {track.base_lap:.0f}s is outside 58-118s")
    needed = 3 if track.spec.style == "fast" else 5
    if len(track.corners) < needed:
        out.append(f"fewer than {needed} corners")
    longest = max((s.length_m for s in track.straights), default=0.0)
    if longest < 450:
        out.append("no straight long enough to overtake on")
    if min(track.speed) < 12:
        out.append("a corner is too tight")
    # parts of the lap that are far apart in distance must not touch in space
    pts = np.stack([track.xs[::6], track.ys[::6]], axis=1)
    gap = np.hypot(*(pts[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))
    n = len(pts)
    sep = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :])
    sep = np.minimum(sep, n - sep)
    size = float(np.hypot(np.ptp(track.xs), np.ptp(track.ys)))
    if bool((gap[sep > 6] < 0.035 * size).any()):
        out.append("two parts of the track are too close together")
    return out


def _layout(rng: random.Random, style: str) -> list[tuple[float, float]]:
    """Control points: a stretched ring whose radius wobbles, with a straight pit side."""
    count = rng.randint(13, 19) if style != "fast" else rng.randint(10, 14)
    wobble = {"fast": 0.24, "street": 0.30, "mountain": 0.42}.get(style, 0.34)
    points = []
    for i in range(count):
        angle = math.pi / 2 - 2 * math.pi * (i + rng.uniform(-0.22, 0.22)) / count
        radius = 1.0 + rng.uniform(-wobble, wobble * 0.5)
        points.append((50 + 46 * radius * math.cos(angle), 22 + 20 * radius * math.sin(angle)))
    # flatten the bottom of the ring into a start/finish straight
    bottom = max(y for _, y in points)
    points = [(x, bottom if y > bottom - 9 and 28 < x < 76 else y) for x, y in points]
    if style == "street":  # snap to a rough grid for square corners
        points = [(round(x / 5) * 5, round(y / 4) * 4) for x, y in points]
    out: list[tuple[float, float]] = []
    for p in points:
        if not out or math.dist(p, out[-1]) > 4.5:
            out.append((round(p[0], 1), round(p[1], 1)))
    return out


def _attempt(rng: random.Random, seed: int, style: str) -> Track:
    points = _layout(rng, style)
    if len(points) < 6:
        raise GenerationError("degenerate layout")
    name = rng.choice(PLACE_A) + rng.choice(PLACE_B)
    length = round(rng.uniform(4.0, 6.2) + (0.5 if style == "fast" else 0.0), 2)
    air = {"desert": 32, "mountain": 13, "forest": 16}.get(style, 23) + rng.randint(-4, 4)
    corner_names = rng.sample(CORNERS, 8)
    spec = TrackSpec(
        id=f"gen_{seed}",
        name=f"{name} {SUFFIX[style]}",
        location=name,
        style=style,
        description=f"Freshly surveyed circuit number {seed}. Nobody knows the braking points yet.",
        round=90,
        length_km=length,
        laps=max(10, round(306 / length)),
        pit_loss_s=round(rng.uniform(18, 24), 1),
        abrasion=round(rng.uniform(0.75, 1.2), 2),
        grip=round(rng.uniform(0.55, 0.7), 2) if style == "street" else 1.0,
        overtaking=round({"fast": 0.9, "street": 0.4}.get(style, 0.6) + rng.uniform(-0.1, 0.1), 2),
        evolution=round(rng.uniform(0.2, 0.7), 2),
        sector_splits=(0.33, 0.66),
        climate=ClimateSpec(
            air_temp=air,
            track_temp=air + rng.randint(4, 12),
            rain_chance=0.03 if style == "desert" else round(rng.uniform(0.1, 0.45), 2),
            night=rng.random() < 0.2,
        ),
        layout=LayoutSpec(points=points, corner_names=corner_names),
    )
    draft = Track(spec)
    # assist zones go on the longest straights that the geometry produced
    best = sorted(draft.straights, key=lambda s: -s.length_m)[:2]
    zones = [ZoneSpec(start=round((s.start + 0.015) % 1.0, 3), end=round((s.end + 0.01) % 1.0, 3)) for s in best]
    return Track(spec.model_copy(update={"overtake_zones": zones}))


def generate_track(seed: int, style: str | None = None, attempts: int = 400) -> Track:
    """The first valid circuit for this seed. The same seed always gives the same circuit."""
    if style is not None and style not in STYLES:
        raise GenerationError(f"unknown style {style!r}; choose from {', '.join(STYLES)}")
    rng = random.Random(f"track:{seed}:{style}")
    chosen = style or rng.choice(STYLES)
    for _ in range(attempts):
        try:
            track = _attempt(rng, seed, chosen)
        except GenerationError:
            continue
        if not problems(track):
            return track
    raise GenerationError(f"no valid circuit for seed {seed} after {attempts} attempts")


def to_toml(spec: TrackSpec) -> str:
    """Serialise a track in the same layout as the built-in files."""

    def quote(text: str) -> str:
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'

    c = spec.climate
    lines = [
        f"id = {quote(spec.id)}",
        f"name = {quote(spec.name)}",
        f"location = {quote(spec.location)}",
        f"style = {quote(spec.style)}",
        f"description = {quote(spec.description)}",
        f"round = {spec.round}",
        f"length_km = {spec.length_km}",
        f"laps = {spec.laps}",
        f"pit_loss_s = {spec.pit_loss_s}",
        f"abrasion = {spec.abrasion}",
        f"grip = {spec.grip}",
        f"overtaking = {spec.overtaking}",
        f"evolution = {spec.evolution}",
        f"sector_splits = [{spec.sector_splits[0]}, {spec.sector_splits[1]}]",
        "",
        "[climate]",
        f"air_temp = {c.air_temp}",
        f"track_temp = {c.track_temp}",
        f"rain_chance = {c.rain_chance}",
        f"night = {str(c.night).lower()}",
        "",
    ]
    for z in spec.overtake_zones:
        lines += ["[[overtake_zones]]", f"start = {z.start}", f"end = {z.end}", ""]
    points = ", ".join(f"[{x}, {y}]" for x, y in spec.layout.points)
    names = ", ".join(quote(n) for n in spec.layout.corner_names)
    lines += ["[layout]", f"points = [{points}]", f"corner_names = [{names}]", ""]
    return "\n".join(lines)
