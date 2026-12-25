"""Which constructor became which. ``lineage`` is the identity the models learn from."""

from __future__ import annotations

# constructor id as used by Jolpica -> (lineage id, first season under that name)
LINEAGE: dict[str, tuple[str, int]] = {
    "mercedes": ("mercedes", 2010),
    "red_bull": ("red_bull", 2005),
    "ferrari": ("ferrari", 1950),
    "mclaren": ("mclaren", 1966),
    "williams": ("williams", 1977),
    "haas": ("haas", 2016),
    # Faenza
    "toro_rosso": ("faenza", 2006),
    "alphatauri": ("faenza", 2020),
    "rb": ("faenza", 2024),
    # Enstone
    "renault": ("enstone", 2002),  # 2010-11 and again 2016-20
    "lotus_f1": ("enstone", 2012),
    "alpine": ("enstone", 2021),
    # Silverstone
    "force_india": ("silverstone", 2008),
    "racing_point": ("silverstone", 2019),
    "aston_martin": ("silverstone", 2021),
    # Hinwil
    "bmw_sauber": ("hinwil", 2006),
    "sauber": ("hinwil", 1993),
    "alfa": ("hinwil", 2019),
    "audi": ("hinwil", 2026),
    # the teams that joined in 2010, and their successors
    "lotus_racing": ("leafield", 2010),
    "caterham": ("leafield", 2012),
    "virgin": ("banbury", 2010),
    "marussia": ("banbury", 2012),
    "manor": ("banbury", 2016),
    "hrt": ("hrt", 2010),
    "cadillac": ("cadillac", 2026),
}


def lineage(constructor: str) -> str:
    """Stable identity of a team across renames. Unknown teams are their own lineage."""
    return LINEAGE.get(constructor, (constructor, 0))[0]
