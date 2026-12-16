"""Calendar, hidden stress regime, observed market series and daily marks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabin.plant.config import MarketConfig, SplitConfig

TRADING_SPLITS = ("train", "val", "test")
_BATCH = 256  # candidate regime paths per draw


def make_calendar(cfg: MarketConfig, split: SplitConfig) -> pd.DataFrame:
    """Day index and split. History days precede trading and belong to the training period;
    trading days are cut chronologically into whole-day train / val / test blocks."""
    n_train = round(cfg.trading_days * split.train)
    n_val = round(cfg.trading_days * split.val)
    n_test = cfg.trading_days - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError("every trading split needs at least one day")
    labels = (
        ["history"] * cfg.history_days + ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    )
    return pd.DataFrame({"day": np.arange(len(labels)), "split": labels})


def make_regime(calendar: pd.DataFrame, cfg: MarketConfig, rng: np.random.Generator) -> np.ndarray:
    """Two-state Markov stress regime (1 = stress).

    Paths are drawn in batches and the first one is kept in which every trading split has at
    least ``min_stress_days`` stress days and a stress share within ``stress_share_band`` of
    the stationary share. Every split then sees both regimes in comparable proportions, and
    worlds drawn with different seeds stay comparable.
    """
    n = len(calendar)
    target = cfg.p_enter_stress / (cfg.p_enter_stress + cfg.p_exit_stress)
    split = calendar["split"].to_numpy()
    for _ in range(100):
        u = rng.random((_BATCH, n))
        z = np.empty((_BATCH, n), dtype=np.int8)
        z[:, 0] = u[:, 0] < target
        for t in range(1, n):
            stay = u[:, t] >= cfg.p_exit_stress
            enter = u[:, t] < cfg.p_enter_stress
            z[:, t] = np.where(z[:, t - 1] == 1, stay, enter)
        ok = np.ones(_BATCH, dtype=bool)
        for name in TRADING_SPLITS:
            days = z[:, split == name]
            ok &= days.sum(axis=1) >= cfg.min_stress_days
            ok &= np.abs(days.mean(axis=1) - target) <= cfg.stress_share_band
        if ok.any():
            return z[int(np.argmax(ok))]
    raise RuntimeError("no regime path meets the split constraints; relax the market config")


def _ar1(n: int, phi: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    x = np.empty(n)
    x[0] = rng.normal(0.0, sd)
    eps = rng.normal(0.0, sd * np.sqrt(1.0 - phi * phi), n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def make_market(
    calendar: pd.DataFrame, regime: np.ndarray, cfg: MarketConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Observed market series ``mkt_0 .. mkt_{k-1}`` in shuffled order, so that names do not
    reveal which series track the regime. Signals are the centred regime plus AR(1) noise;
    distractors are slow AR(1) series. Returns the frame and the hidden role of each column."""
    n = len(calendar)
    centred = regime - cfg.p_enter_stress / (cfg.p_enter_stress + cfg.p_exit_stress)
    series = [centred + _ar1(n, cfg.signal_ar, cfg.signal_noise, rng) for _ in range(cfg.n_signals)]
    series += [_ar1(n, cfg.distractor_ar, 1.0, rng) for _ in range(cfg.n_distractors)]
    order = rng.permutation(len(series))
    market = calendar.copy()
    for i, k in enumerate(order):
        market[f"mkt_{i}"] = series[k]
    market["true_regime"] = regime
    roles = tuple("signal" if k < cfg.n_signals else "distractor" for k in order)
    return market, roles


def make_marks(
    bonds: pd.DataFrame, n_days: int, cfg: MarketConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Daily mark-to-market returns (bps) for every bond on every day.

    ``r = market_beta * g_t + comove_beta * f_{cluster, t} + e``, rescaled to ``mark_vol_bps``.
    The cluster factor is what makes the latent cluster visible through co-movement.
    """
    cluster = bonds["true_cluster"].to_numpy()
    n_bonds, n_clusters = cluster.size, cluster.max() + 1
    g = rng.standard_normal((n_days, 1))
    f = rng.standard_normal((n_days, n_clusters))
    e = rng.standard_normal((n_days, n_bonds))
    r = cfg.market_beta * g + cfg.comove_beta * f[:, cluster] + e
    r *= cfg.mark_vol_bps / np.sqrt(cfg.market_beta**2 + cfg.comove_beta**2 + 1.0)
    return pd.DataFrame(
        {
            "day": np.repeat(np.arange(n_days), n_bonds),
            "bond_id": np.tile(bonds["bond_id"].to_numpy(), n_days),
            "ret_bps": r.ravel(),
        }
    )
