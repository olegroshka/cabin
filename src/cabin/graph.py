"""Relational views of the bond universe, from training-period data only.

Each view keeps every bond's ``k`` strongest positive relations, symmetrised and unweighted:

* ``co_trade``     bonds that appeared together in training baskets;
* ``co_movement``  bonds whose de-meaned daily marks correlate over the training period;
* ``issuer``       bonds of the same issuer.

Attribute features cannot tell apart two bonds whose attributes are identical, however their
neighbours are arranged. So each data-driven view also yields a spectral encoding, the
leading eigenvectors of its normalised adjacency. These place structurally similar bonds
close together.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cabin.data import ObservedWorld
from cabin.plant.relations import co_movement, co_trade, structure

VIEWS = ("co_trade", "co_movement", "issuer")
SPECTRAL_VIEWS = ("co_trade", "co_movement")


@dataclass(frozen=True)
class Graph:
    views: tuple[str, ...]
    adjacency: np.ndarray  # (views, n, n), row-normalised for mean aggregation
    encoding: np.ndarray  # (n, spectral_dim * spectral views)


def build_graph(
    obs: ObservedWorld,
    views: tuple[str, ...] = VIEWS,
    k: int = 10,
    spectral_dim: int = 16,
) -> Graph:
    n = len(obs.bonds)
    strength = {
        "co_trade": lambda: co_trade(obs.trades, n),
        "co_movement": lambda: co_movement(obs.marks, obs.market),
        "issuer": lambda: structure(obs.bonds)["issuer"].astype(np.float64),
    }
    adjacency, encoding = [], []
    for view in views:
        a = top_k(strength[view](), k)
        degree = a.sum(axis=1, keepdims=True)
        adjacency.append(np.divide(a, degree, out=np.zeros_like(a), where=degree > 0))
        if view in SPECTRAL_VIEWS:
            encoding.append(spectral(a, spectral_dim))
    return Graph(
        views=views,
        adjacency=np.stack(adjacency).astype(np.float32),
        encoding=(np.concatenate(encoding, axis=1) if encoding else np.zeros((n, 0))).astype(
            np.float32
        ),
    )


def top_k(strength: np.ndarray, k: int) -> np.ndarray:
    """Binary symmetric adjacency keeping each node's ``k`` strongest positive relations."""
    n = strength.shape[0]
    s = strength.astype(np.float64).copy()
    np.fill_diagonal(s, -np.inf)
    best = np.argsort(-s, axis=1, kind="stable")[:, :k]
    rows = np.repeat(np.arange(n), best.shape[1])
    keep = s[rows, best.ravel()] > 0
    a = np.zeros((n, n))
    a[rows[keep], best.ravel()[keep]] = 1.0
    return np.maximum(a, a.T)


def spectral(adjacency: np.ndarray, dim: int) -> np.ndarray:
    """Leading eigenvectors of ``D^-1/2 A D^-1/2``, scaled by ``sqrt(n)``, signs fixed."""
    degree = adjacency.sum(axis=1)
    scale = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    _, vectors = np.linalg.eigh(scale[:, None] * adjacency * scale[None, :])
    lead = vectors[:, ::-1][:, :dim]
    lead = lead * np.sign(lead[np.argmax(np.abs(lead), axis=0), np.arange(lead.shape[1])])
    return lead * np.sqrt(adjacency.shape[0])
