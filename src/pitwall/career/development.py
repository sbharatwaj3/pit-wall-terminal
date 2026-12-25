"""The car development tree."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True, frozen=True)
class Upgrade:
    id: str
    name: str
    branch: str
    cost: float  # millions
    races: int  # race weekends until it is on the car
    needs: tuple[str, ...] = ()
    power: float = 0.0
    aero: float = 0.0
    reliability: float = 0.0
    pit_crew: float = 0.0
    text: str = field(default="")

    def effect(self) -> str:
        parts = [
            f"{value:+.1f} {label}"
            for value, label in (
                (self.power, "power"),
                (self.aero, "aero"),
                (self.reliability, "reliability"),
                (self.pit_crew, "pit crew"),
            )
            if value
        ]
        return ", ".join(parts)


BRANCHES = ("Aero", "Power", "Reliability", "Operations")

TREE: dict[str, Upgrade] = {
    u.id: u
    for u in (
        Upgrade(
            "aero_floor", "Sculpted floor edges", "Aero", 4.0, 1, aero=1.2, text="Cheap grip hiding in plain sight."
        ),
        Upgrade("aero_wing", "Three-piece front wing", "Aero", 6.0, 2, ("aero_floor",), aero=1.6),
        Upgrade("aero_cooling", "Slim cooling ducts", "Aero", 6.5, 2, ("aero_floor",), aero=1.8, reliability=-0.8),
        Upgrade("aero_diffuser", "Stepped diffuser", "Aero", 9.0, 3, ("aero_wing",), aero=2.3),
        Upgrade("aero_package", "Full bodywork package", "Aero", 13.0, 3, ("aero_diffuser", "aero_cooling"), aero=3.0),
        Upgrade("power_map", "Ignition remap", "Power", 4.0, 1, power=1.2),
        Upgrade("power_intake", "Resonant intake", "Power", 6.0, 2, ("power_map",), power=1.6),
        Upgrade("power_battery", "Denser battery cells", "Power", 7.0, 2, ("power_map",), power=1.7, reliability=-0.6),
        Upgrade("power_turbo", "Split-shaft turbo", "Power", 9.5, 3, ("power_intake",), power=2.4, reliability=-1.0),
        Upgrade("power_unit", "Next-generation engine", "Power", 13.5, 3, ("power_turbo", "power_battery"), power=3.0),
        Upgrade("rel_checks", "Double inspection", "Reliability", 2.5, 1, reliability=2.0),
        Upgrade("rel_seals", "Ceramic seals", "Reliability", 4.5, 2, ("rel_checks",), reliability=2.5),
        Upgrade(
            "rel_gearbox", "Forged gear cluster", "Reliability", 6.5, 2, ("rel_seals",), reliability=3.0, power=0.4
        ),
        Upgrade("rel_rig", "Full-car endurance rig", "Reliability", 9.0, 3, ("rel_gearbox",), reliability=4.0),
        Upgrade("ops_drills", "Dawn pit drills", "Operations", 2.0, 1, pit_crew=2.5),
        Upgrade("ops_guns", "Lighter wheel guns", "Operations", 4.0, 1, ("ops_drills",), pit_crew=3.5),
        Upgrade("ops_sim", "Overnight simulator crew", "Operations", 6.0, 2, ("ops_drills",), aero=0.7, power=0.7),
        Upgrade("ops_jack", "Swivel jacks", "Operations", 5.5, 2, ("ops_guns",), pit_crew=4.5),
    )
}


def available(done: list[str], active: list[str]) -> list[Upgrade]:
    """Upgrades whose prerequisites are complete and that are not already under way."""
    return [u for u in TREE.values() if u.id not in done and u.id not in active and all(n in done for n in u.needs)]
