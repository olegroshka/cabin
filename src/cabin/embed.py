"""Label-free bond embeddings, learned JEPA-style from the observed relations.

A latent concept that drives costs (here, which holder base a bond belongs to) is visible only
through relations: bonds of one cluster tend to be traded together and to move together.
Each is a weak, noisy signal. The embedding is learned to keep what two independent samples
of that evidence agree on:

* a *view* of a bond is its co-trade profile over a random half of the training baskets,
  together with its returns over a random half of the training-period days;
* a linear encoder maps a view to an embedding, and a small predictor maps the embedding of
  one view to the embedding of the complementary view (a joint-embedding predictive
  architecture, JEPA: the prediction is made in embedding space, not in data space);
* SIGReg (Balestriero & LeCun, 2025, "LeJEPA") keeps the embeddings from collapsing by
  pulling random one-dimensional projections of them toward a standard normal.

What one half of the evidence cannot predict about the other half (each bond's own noise) is
not worth encoding, so the embedding keeps the shared structure. It uses no cost, no label and
no ground truth: only basket membership over the training split and marks over the history and
training splits.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from cabin.data import TRAINING_PERIOD, ObservedWorld

EVIDENCE = ("baskets", "days")


@dataclass(frozen=True)
class JepaConfig:
    evidence: tuple[str, ...] = EVIDENCE
    dim: int = 16
    sigreg_weight: float = 10.0
    steps: int = 3000
    lr: float = 1e-3
    seed: int = 0
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not self.evidence or set(self.evidence) - set(EVIDENCE):
            raise ValueError(f"evidence must be a non-empty subset of {EVIDENCE}")


def sigreg(z: Tensor, directions: int = 64, t_max: float = 3.0, points: int = 17) -> Tensor:
    """Sketched isotropic Gaussian regulariser.

    Projects the batch on random unit directions and measures, for each projection, the
    Epps-Pulley distance between its empirical characteristic function and that of N(0, 1),
    weighted by the Gaussian window ``exp(-t^2 / 2)``. Zero for standard normal embeddings,
    large for collapsed ones.
    """
    u = torch.randn(z.shape[1], directions, device=z.device, dtype=z.dtype)
    x = z @ (u / u.norm(dim=0, keepdim=True))
    t = torch.linspace(0.0, t_max, points, device=z.device, dtype=z.dtype)
    xt = x.unsqueeze(-1) * t
    target = torch.exp(-0.5 * t**2)
    gap = (torch.cos(xt).mean(0) - target) ** 2 + torch.sin(xt).mean(0) ** 2
    return torch.trapezoid(gap * target, t, dim=-1).mean()


def basket_membership(obs: ObservedWorld) -> np.ndarray:
    """(training baskets, bonds) 0/1 membership."""
    lines = obs.lines("train")
    lines = lines[lines["basket"] >= 0]
    position = pd.Series(np.arange(len(obs.bonds)), index=obs.bonds["bond_id"])
    codes, baskets = pd.factorize(lines["basket"])
    m = np.zeros((len(baskets), len(obs.bonds)), dtype=np.float32)
    m[codes, position[lines["bond_id"]].to_numpy()] = 1.0
    return m


def training_returns(obs: ObservedWorld) -> np.ndarray:
    """(bonds, days) returns over the history and training splits, net of each day's market
    move, on unit scale."""
    days = obs.market.loc[obs.market["split"].isin(TRAINING_PERIOD), "day"]
    marks = obs.marks[obs.marks["day"].isin(days)]
    r = marks.pivot(index="day", columns="bond_id", values="ret_bps")
    r = r.reindex(columns=obs.bonds["bond_id"]).to_numpy(dtype=np.float64)
    r = r - r.mean(axis=1, keepdims=True)
    return (r / r.std()).T.astype(np.float32)


class _Views:
    """Builds the encoder input of a bond from weights over baskets and over days."""

    def __init__(self, obs: ObservedWorld, evidence: tuple[str, ...], device: str) -> None:
        self.membership = (
            torch.tensor(basket_membership(obs), device=device) if "baskets" in evidence else None
        )
        self.returns = (
            torch.tensor(training_returns(obs), device=device) if "days" in evidence else None
        )
        self.n_bonds = len(obs.bonds)
        self.device = device

    @property
    def width(self) -> int:
        out = 0
        if self.membership is not None:
            out += self.n_bonds
        if self.returns is not None:
            out += self.returns.shape[1]
        return out

    def halves(self, generator: torch.Generator) -> tuple[Tensor | None, Tensor | None]:
        def half(n: int) -> Tensor:
            return (torch.rand(n, generator=generator, device=self.device) < 0.5).float()

        b = half(self.membership.shape[0]) if self.membership is not None else None
        d = half(self.returns.shape[1]) if self.returns is not None else None
        return b, d

    def full(self) -> tuple[Tensor | None, Tensor | None]:
        b = (
            torch.ones(self.membership.shape[0], device=self.device)
            if self.membership is not None
            else None
        )
        d = (
            torch.ones(self.returns.shape[1], device=self.device)
            if self.returns is not None
            else None
        )
        return b, d

    def __call__(self, baskets: Tensor | None, days: Tensor | None) -> Tensor:
        parts = []
        if self.membership is not None and baskets is not None:
            m = self.membership
            counts = (m * baskets[:, None]).T @ m
            counts = counts * (1.0 - torch.eye(self.n_bonds, device=self.device))
            parts.append(10.0 * counts / counts.sum(1, keepdim=True).clamp_min(1.0))
        if self.returns is not None and days is not None:
            seen = days.sum().clamp_min(1.0)
            parts.append(self.returns * days * (days.numel() / seen))
        return torch.cat(parts, dim=1)


def learn_embedding(obs: ObservedWorld, cfg: JepaConfig | None = None) -> np.ndarray:
    """Standardised (bonds, dim) embedding learned from the observed relations."""
    cfg = cfg or JepaConfig()
    torch.manual_seed(cfg.seed)
    generator = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
    views = _Views(obs, cfg.evidence, cfg.device)
    encoder = nn.Linear(views.width, cfg.dim).to(cfg.device)
    predictor = nn.Sequential(nn.Linear(cfg.dim, 64), nn.GELU(), nn.Linear(64, cfg.dim)).to(
        cfg.device
    )
    opt = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=cfg.lr)
    full = views.full()
    for _ in range(cfg.steps):
        b, d = views.halves(generator)
        context = encoder(views(b, d))
        target = encoder(views(_flip(b), _flip(d)))
        loss = nn.functional.mse_loss(predictor(context), target)
        loss = loss + cfg.sigreg_weight * sigreg(encoder(views(*full)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        z = encoder(views(*full)).double().cpu().numpy()
    return ((z - z.mean(0)) / np.maximum(z.std(0), 1e-9)).astype(np.float32)


def principal_components(obs: ObservedWorld) -> np.ndarray:
    """Classical comparison: principal components of the training returns, keeping those above
    the Marchenko-Pastur noise edge, whitened."""
    r = training_returns(obs).astype(np.float64)
    p, n = r.shape
    u, s, _ = np.linalg.svd(r, full_matrices=False)
    edge = (r**2).mean() * (1.0 + np.sqrt(p / n)) ** 2
    k = max(int((s**2 / n > edge).sum()), 1)
    return (u[:, :k] * np.sqrt(p)).astype(np.float32)


def _flip(half: Tensor | None) -> Tensor | None:
    return None if half is None else 1.0 - half
