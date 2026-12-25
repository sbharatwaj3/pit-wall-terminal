"""StrengthNet inference in plain numpy, so playing needs no PyTorch.

Architecture: embeddings (driver, team lineage, circuit) joined with standardised numeric
features, an MLP trunk with layer norm and GELU, and three linear heads: race strength,
retirement logit and qualifying strength. ``train.py`` learns the weights.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .features import ALL_NUMERIC, UNKNOWN, RaceRows

Array = NDArray[np.float64]
FORMAT = 2  # of saved networks; bump it whenever the file layout changes


def _gelu(x: Array) -> Array:
    """Exact GELU via the error function (Abramowitz-Stegun is not precise enough to match training)."""
    return np.asarray(0.5 * x * (1.0 + _erf(x / math.sqrt(2.0))))


_erf_ufunc = np.frompyfunc(math.erf, 1, 1)


def _erf(x: Array) -> Array:
    return np.asarray(_erf_ufunc(x), dtype=np.float64)


def apply_scale(strength: Array, temperature: float, stretch: float) -> Array:
    """Calibration of raw strengths: spread out the cars above the median, then divide by the temperature."""
    above = np.maximum(0.0, strength - np.median(strength))
    return np.asarray((strength + stretch * above) / temperature)


@dataclass(slots=True)
class Prediction:
    """Calibrated output for one race, aligned with ``RaceRows.rows``."""

    strength: Array
    dnf: Array
    quali: Array


@dataclass(slots=True)
class NetWeights:
    """One trained network."""

    vocab: dict[str, dict[str, int]]  # "driver" / "lineage" / "circuit" -> name -> row
    arrays: dict[str, Array]
    layers: int

    def forward(self, race: RaceRows) -> tuple[Array, Array, Array]:
        """Raw (race strength, retirement logit, qualifying strength)."""
        a = self.arrays
        x = (race.matrix() - a["mean"]) / a["std"]
        parts = [np.clip(x, -5.0, 5.0)]
        for kind in ("driver", "lineage", "circuit"):
            table = self.vocab[kind]
            ids = [table.get(getattr(r, kind), table[UNKNOWN]) for r in race.rows]
            parts.append(a[f"emb_{kind}"][ids])
        h = np.concatenate(parts, axis=1)
        for i in range(self.layers):
            h = h @ a[f"w{i}"].T + a[f"b{i}"]
            mu = h.mean(axis=1, keepdims=True)
            var = h.var(axis=1, keepdims=True)
            h = (h - mu) / np.sqrt(var + 1e-5) * a[f"ln_w{i}"] + a[f"ln_b{i}"]
            h = _gelu(h)
        out = h @ a["head_w"].T + a["head_b"]
        # a direct linear path from the inputs to the heads keeps small-data behaviour sensible
        out = out + parts[0] @ a["skip_w"].T
        return out[:, 0], out[:, 1], out[:, 2]


@dataclass(slots=True)
class StrengthNet:
    """An ensemble of networks plus the calibration learned on out-of-sample seasons."""

    members: list[NetWeights]
    uses_grid: bool
    temperature: float = 1.0
    stretch: float = 0.0  # extra spread between the front half of the field, which is more predictable
    quali_temperature: float = 1.0
    quali_stretch: float = 0.0
    dnf_scale: float = 1.0
    dnf_shift: float = 0.0
    trained_through: str = ""

    def raw(self, race: RaceRows) -> tuple[Array, Array, Array]:
        outs = [m.forward(race) for m in self.members]
        strength = np.mean([o[0] - o[0].mean() for o in outs], axis=0)
        dnf = np.mean([o[1] for o in outs], axis=0)
        quali = np.mean([o[2] - o[2].mean() for o in outs], axis=0)
        return strength, dnf, quali

    def predict(self, race: RaceRows) -> Prediction:
        strength, logit, quali = self.raw(race)
        p = 1.0 / (1.0 + np.exp(-(logit * self.dnf_scale + self.dnf_shift)))
        scaled = apply_scale(strength, self.temperature, self.stretch)
        return Prediction(scaled, np.clip(p, 0.01, 0.6), apply_scale(quali, self.quali_temperature, self.quali_stretch))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format": FORMAT, "numeric": list(ALL_NUMERIC), "uses_grid": self.uses_grid,
            "temperature": self.temperature, "stretch": self.stretch,
            "quali_temperature": self.quali_temperature, "quali_stretch": self.quali_stretch,
            "dnf_scale": self.dnf_scale, "dnf_shift": self.dnf_shift, "trained_through": self.trained_through,
            "members": [{"vocab": m.vocab, "layers": m.layers} for m in self.members],
        }  # fmt: skip
        arrays = {f"m{i}_{k}": v.astype(np.float16) for i, m in enumerate(self.members) for k, v in m.arrays.items()}
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: Path) -> StrengthNet:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            if meta["format"] != FORMAT or tuple(meta["numeric"]) != ALL_NUMERIC:
                raise ValueError(
                    "this model was trained for a different version of the feature set; run `pitwall train`"
                )
            members = []
            for i, m in enumerate(meta["members"]):
                prefix = f"m{i}_"
                arrays = {k[len(prefix) :]: data[k].astype(np.float64) for k in data.files if k.startswith(prefix)}
                members.append(NetWeights(m["vocab"], arrays, m["layers"]))
        keys = (
            "temperature",
            "stretch",
            "quali_temperature",
            "quali_stretch",
            "dnf_scale",
            "dnf_shift",
            "trained_through",
        )
        return cls(members, meta["uses_grid"], **{k: meta[k] for k in keys})
