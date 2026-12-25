"""Themes: a Textual theme for the widgets plus semantic colours for our own drawing."""

from __future__ import annotations

from dataclasses import dataclass

from textual.theme import Theme

from ..sim.tyres import SPECS, Compound


@dataclass(slots=True, frozen=True)
class Palette:
    name: str
    title: str
    dark: bool
    bg: str
    panel: str
    fg: str
    dim: str
    accent: str
    good: str
    warn: str
    bad: str
    best: str  # fastest-of-all highlight
    select: str  # background of the player's rows
    track: str
    zone: str
    soft: str
    medium: str
    hard: str
    inter: str
    wet: str
    symbols: bool = False  # add words/shapes wherever colour carries meaning

    def tyre(self, compound: Compound) -> str:
        return str(getattr(self, compound.value))

    def tyre_letter(self, compound: Compound) -> str:
        return SPECS[compound].letter

    def level(self, value: float, warn: float = 0.6, bad: float = 0.82) -> str:
        """Colour for a 0-1 quantity where high is bad."""
        return self.bad if value >= bad else self.warn if value >= warn else self.good

    def theme(self) -> Theme:
        return Theme(
            name=f"pw-{self.name}",
            primary=self.accent,
            secondary=self.zone,
            accent=self.accent,
            foreground=self.fg,
            background=self.bg,
            surface=self.bg,
            panel=self.panel,
            success=self.good,
            warning=self.warn,
            error=self.bad,
            dark=self.dark,
            variables={
                "footer-key-foreground": self.accent,
                "block-cursor-background": self.accent,
                "block-cursor-foreground": self.bg,
                "border": self.dim,
            },
        )


PALETTES: dict[str, Palette] = {
    p.name: p
    for p in (
        Palette(
            "midnight", "Midnight Pit Lane", True, "#0b0f17", "#151c29", "#dbe4f0", "#7a8aa3", "#ffb02e", "#4ade80",
            "#facc15", "#ff5c5c", "#c084fc", "#24324a", "#62728c", "#2dd4bf",
            "#ff5c5c", "#facc15", "#f1f5f9", "#4ade80", "#60a5fa",
        ),
        Palette(
            "amber", "Amber Terminal", True, "#120c02", "#201604", "#ffc861", "#a57a2c", "#ffe7ac", "#ffd666",
            "#ff9f1c", "#ff5a36", "#fff3d1", "#3d2a08", "#8a6420", "#ffb000",
            "#ff6a45", "#ffc02e", "#fff3d1", "#b8d86b", "#8fb7d9",
        ),
        Palette(
            "daylight", "Daylight Paddock", False, "#f7f5ef", "#e9e5da", "#1f2933", "#667080", "#b3401f", "#1b7f3b",
            "#946200", "#c21f1f", "#7c3aed", "#d5dfee", "#8d97a5", "#0b7285",
            "#c21f1f", "#946200", "#3b4654", "#1b7f3b", "#1d5fbf",
        ),
        Palette(
            "forest", "Forest Stage", True, "#0a130e", "#13211a", "#dcebdf", "#7d9a86", "#f4a259", "#7bd389",
            "#f2cc5c", "#f25f5c", "#d5a6ff", "#21392c", "#5f7f6b", "#5bc8c0",
            "#f25f5c", "#f2cc5c", "#eef5ef", "#7bd389", "#6cb1f5",
        ),
        Palette(
            "contrast", "High Contrast", True, "#000000", "#000000", "#ffffff", "#d0d0d0", "#ffff00", "#00ff7f",
            "#ffd700", "#ff7a7a", "#ffffff", "#00407a", "#b0b0b0", "#00ffff",
            "#ff7a7a", "#ffd700", "#ffffff", "#00ff7f", "#7fc4ff", True,
        ),
    )
}  # fmt: skip


def get_palette(name: str, accessible: bool = False) -> Palette:
    if accessible:
        return PALETTES["contrast"]
    return PALETTES.get(name, PALETTES["midnight"])
