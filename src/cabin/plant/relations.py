"""Relations between bonds that a model can observe, built from training-period data only.

* co-trade: how often two bonds appeared in the same training basket;
* co-movement: correlation of daily mark returns over history and training days,
  after removing each day's cross-sectional mean;
* structure: same issuer, same sector.

Nothing here reads validation or test data, and nothing reads ground truth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRAINING_PERIOD = ("history", "train")


def co_trade(
    trades: pd.DataFrame, n_bonds: int, splits: tuple[str, ...] = ("train",)
) -> np.ndarray:
    """Number of baskets in ``splits`` that contain both bonds (zero diagonal)."""
    lines = trades[(trades["basket"] >= 0) & trades["split"].isin(splits)]
    basket = pd.factorize(lines["basket"])[0]
    incidence = np.zeros((basket.max(initial=-1) + 1, n_bonds), dtype=np.float32)
    incidence[basket, lines["bond_id"].to_numpy()] = 1.0
    counts = incidence.T @ incidence
    np.fill_diagonal(counts, 0.0)
    return counts


def co_movement(
    marks: pd.DataFrame, market: pd.DataFrame, splits: tuple[str, ...] = TRAINING_PERIOD
) -> np.ndarray:
    """Correlation of de-meaned daily returns over the days in ``splits`` (zero diagonal)."""
    days = market.loc[market["split"].isin(splits), "day"]
    returns = (
        marks[marks["day"].isin(days)]
        .pivot(index="day", columns="bond_id", values="ret_bps")
        .to_numpy()
    )
    returns = returns - returns.mean(axis=1, keepdims=True)
    corr = np.corrcoef(returns, rowvar=False)
    np.fill_diagonal(corr, 0.0)
    return corr


def structure(bonds: pd.DataFrame) -> dict[str, np.ndarray]:
    """Boolean same-issuer and same-sector adjacency (zero diagonal)."""
    out = {}
    for name in ("issuer", "sector"):
        v = bonds[name].to_numpy()
        a = v[:, None] == v[None, :]
        np.fill_diagonal(a, False)
        out[name] = a
    return out


def purity_at_k(strength: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    """Share of each bond's ``k`` strongest positive relations that share its label."""
    order = np.argsort(-strength, axis=1, kind="stable")[:, :k]
    rows = np.arange(strength.shape[0])[:, None]
    positive = strength[rows, order] > 0
    same = labels[order] == labels[:, None]
    return float((same & positive).sum() / max(positive.sum(), 1))


def chance_purity(labels: np.ndarray) -> float:
    """Purity of uniformly random neighbours."""
    counts = np.bincount(labels)
    n = labels.size
    return float((counts * (counts - 1)).sum() / (n * (n - 1)))
