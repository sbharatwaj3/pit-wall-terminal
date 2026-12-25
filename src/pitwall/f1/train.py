"""Training StrengthNet with PyTorch. Only needed for `pitwall train` and `pitwall backtest`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .features import ALL_NUMERIC, UNKNOWN, RaceRows
from .net import NetWeights, StrengthNet


@dataclass(slots=True, frozen=True)
class Config:
    """Hyper-parameters. Chosen on 2018-2021 only; see MODEL_CARD.md."""

    hidden: tuple[int, ...] = (128, 64)  # 256-128-64 overfitted
    emb_driver: int = 8
    emb_lineage: int = 6
    emb_circuit: int = 4
    dropout: float = 0.3
    emb_dropout: float = 0.25  # chance that an identity is hidden during training
    lr: float = 5e-4
    weight_decay: float = 0.03
    epochs: int = 25
    batch: int = 16
    w_dnf: float = 0.4
    w_quali: float = 0.4
    half_life: float = 4.0  # seasons after which a race counts half
    top_weight: float = 3.0  # >1 stresses the front of the order in the ranking loss
    attention: bool = False  # let entrants look at each other before scoring
    members: int = 5


@dataclass(slots=True)
class Batch:
    x: torch.Tensor  # races, cars, features
    ids: torch.Tensor  # races, cars, 3
    mask: torch.Tensor  # races, cars: a real entrant
    race_order: torch.Tensor  # races, cars: indices, winner first; classified cars only
    race_count: torch.Tensor
    quali_order: torch.Tensor
    quali_count: torch.Tensor
    dnf: torch.Tensor
    dnf_mask: torch.Tensor
    weight: torch.Tensor


def plackett_luce_loss(
    strength: torch.Tensor, order: torch.Tensor, count: torch.Tensor, top_weight: float = 1.0
) -> torch.Tensor:
    """Negative log-likelihood per race, averaged over the ranked places. Shape: (races,)."""
    n = strength.shape[1]
    ranked = torch.gather(strength, 1, order)
    place = torch.arange(n, device=strength.device)[None, :]
    valid = place < count[:, None]
    ranked = ranked.masked_fill(~valid, -1e9)
    tail = torch.logcumsumexp(ranked.flip(1), dim=1).flip(1)
    weight = 1.0 + (top_weight - 1.0) * torch.exp(-place / 3.0)
    terms = (tail - ranked).masked_fill(~valid, 0.0) * weight
    return terms.sum(1) / (weight * valid).sum(1).clamp(min=1.0)


class Net(nn.Module):
    def __init__(self, sizes: tuple[int, int, int], cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        dims = (cfg.emb_driver, cfg.emb_lineage, cfg.emb_circuit)
        self.embeddings = nn.ModuleList(nn.Embedding(n, d) for n, d in zip(sizes, dims, strict=True))
        for e in self.embeddings:
            nn.init.normal_(e.weight, 0.0, 0.05)  # type: ignore[arg-type]
        width = len(ALL_NUMERIC) + sum(dims)
        self.linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        for h in cfg.hidden:
            self.linears.append(nn.Linear(width, h))
            self.norms.append(nn.LayerNorm(h))
            width = h
        self.attention = (
            nn.MultiheadAttention(width, 4, dropout=cfg.dropout, batch_first=True) if cfg.attention else None
        )
        self.head = nn.Linear(width, 3)
        self.skip = nn.Linear(len(ALL_NUMERIC), 3, bias=False)
        nn.init.zeros_(self.skip.weight)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        parts = [x]
        for i, e in enumerate(self.embeddings):
            index = ids[:, :, i]
            if self.training and self.cfg.emb_dropout:
                hide = torch.rand(index.shape) < self.cfg.emb_dropout
                index = torch.where(hide, torch.zeros_like(index), index)
            parts.append(e(index))
        h = torch.cat(parts, dim=2)
        for linear, norm in zip(self.linears, self.norms, strict=True):
            h = self.drop(nn.functional.gelu(norm(linear(h))))
        if self.attention is not None:
            h = h + self.attention(h, h, h, key_padding_mask=~mask, need_weights=False)[0]
        out: torch.Tensor = self.head(h) + self.skip(x)
        return out


def build_vocab(races: list[RaceRows], minimum: int = 8) -> dict[str, dict[str, int]]:
    """Identities seen at least ``minimum`` times get their own embedding; the rest share row 0."""
    vocab: dict[str, dict[str, int]] = {}
    for kind in ("driver", "lineage", "circuit"):
        counts: dict[str, int] = {}
        for race in races:
            for r in race.rows:
                name = getattr(r, kind)
                counts[name] = counts.get(name, 0) + 1
        keep = sorted(k for k, c in counts.items() if c >= minimum)
        vocab[kind] = {UNKNOWN: 0, **{k: i + 1 for i, k in enumerate(keep)}}
    return vocab


def collate(
    races: list[RaceRows], vocab: dict[str, dict[str, int]], mean: np.ndarray, std: np.ndarray, half: float
) -> Batch:
    n, width = len(races), max(len(r.rows) for r in races)
    newest = max(r.event.season for r in races)
    x = np.zeros((n, width, len(ALL_NUMERIC)), dtype=np.float32)
    ids = np.zeros((n, width, 3), dtype=np.int64)
    mask = np.zeros((n, width), dtype=bool)
    dnf = np.zeros((n, width), dtype=np.float32)
    dnf_mask = np.zeros((n, width), dtype=np.float32)
    orders = np.tile(np.arange(width), (2, n, 1))
    counts = np.zeros((2, n), dtype=np.int64)
    weight = np.zeros(n, dtype=np.float32)
    for i, race in enumerate(races):
        m = len(race.rows)
        x[i, :m] = np.clip((race.matrix() - mean) / std, -5, 5)
        mask[i, :m] = True
        weight[i] = 0.5 ** ((newest - race.event.season) / half)
        for j, (row, e) in enumerate(zip(race.rows, race.entrants, strict=True)):
            for k, kind in enumerate(("driver", "lineage", "circuit")):
                ids[i, j, k] = vocab[kind].get(getattr(row, kind), 0)
            dnf[i, j] = float(e.retired)
            dnf_mask[i, j] = float(e.outcome in ("finished", "retired"))
        for q, attr in enumerate(("classified", "quali")):
            ranked = sorted(
                (j for j, e in enumerate(race.entrants) if getattr(e, attr)),
                key=lambda j: getattr(race.entrants[j], attr),
            )
            rest = [j for j in range(width) if j not in ranked]
            orders[q, i] = ranked + rest
            counts[q, i] = len(ranked)
    t = torch.from_numpy
    return Batch(
        t(x), t(ids), t(mask), t(orders[0]), t(counts[0]), t(orders[1]), t(counts[1]), t(dnf), t(dnf_mask), t(weight)
    )


def _loss(out: torch.Tensor, b: Batch, idx: torch.Tensor, cfg: Config) -> torch.Tensor:
    w = b.weight[idx]
    race = plackett_luce_loss(out[:, :, 0], b.race_order[idx], b.race_count[idx], cfg.top_weight)
    quali = plackett_luce_loss(out[:, :, 2], b.quali_order[idx], b.quali_count[idx])
    bce = nn.functional.binary_cross_entropy_with_logits(out[:, :, 1], b.dnf[idx], reduction="none")
    m = b.dnf_mask[idx]
    dnf = (bce * m).sum(1) / m.sum(1).clamp(min=1.0)
    return ((race + cfg.w_dnf * dnf + cfg.w_quali * quali) * w).sum() / w.sum()


def train_member(
    races: list[RaceRows], cfg: Config, seed: int
) -> tuple[Net, dict[str, dict[str, int]], np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    stacked = np.concatenate([r.matrix() for r in races])
    mean, std = stacked.mean(0), stacked.std(0)
    std = np.where(std < 1e-6, 1.0, std)
    vocab = build_vocab(races)
    data = collate(races, vocab, mean, std, cfg.half_life)
    net = Net((len(vocab["driver"]), len(vocab["lineage"]), len(vocab["circuit"])), cfg)
    with torch.no_grad():  # start the retirement head at the base rate
        rate = float((data.dnf * data.dnf_mask).sum() / data.dnf_mask.sum())
        net.head.bias[1] = math.log(rate / (1 - rate))
    optimiser = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * math.ceil(len(races) / cfg.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, cfg.lr, total_steps=steps, pct_start=0.15)
    net.train()
    for _ in range(cfg.epochs):
        for chunk in np.array_split(rng.permutation(len(races)), math.ceil(len(races) / cfg.batch)):
            idx = torch.from_numpy(chunk)
            loss = _loss(net(data.x[idx], data.ids[idx], data.mask[idx]), data, idx, cfg)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimiser.step()
            schedule.step()
    net.eval()
    return net, vocab, mean, std


def to_numpy(net: Net, vocab: dict[str, dict[str, int]], mean: np.ndarray, std: np.ndarray) -> NetWeights:
    if net.attention is not None:
        raise ValueError("the attention variant is a research option and has no numpy export")
    get = lambda t: t.detach().numpy().astype(np.float64)
    arrays = {"mean": mean, "std": std, "head_w": get(net.head.weight), "head_b": get(net.head.bias)}
    arrays["skip_w"] = get(net.skip.weight)
    for kind, e in zip(("driver", "lineage", "circuit"), net.embeddings, strict=True):
        arrays[f"emb_{kind}"] = get(e.weight)
    for i, (linear, norm) in enumerate(zip(net.linears, net.norms, strict=True)):
        arrays |= {f"w{i}": get(linear.weight), f"b{i}": get(linear.bias)}
        arrays |= {f"ln_w{i}": get(norm.weight), f"ln_b{i}": get(norm.bias)}
    return NetWeights(vocab, arrays, len(net.linears))


def train(races: list[RaceRows], cfg: Config | None = None, seed: int = 0) -> StrengthNet:
    """Train an ensemble on finished races. Deterministic for a given seed on one machine."""
    cfg = cfg or Config()
    if not races:
        raise ValueError("no races to train on")
    members = [to_numpy(*train_member(races, cfg, seed * 100 + i)) for i in range(cfg.members)]
    last = races[-1].event
    return StrengthNet(members, races[-1].has_grid, trained_through=f"{last.season} round {last.round}")
