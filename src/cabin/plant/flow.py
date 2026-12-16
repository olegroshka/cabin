"""Trade flow: portfolio baskets and single-line trades."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabin.plant.config import FlowConfig

THEMES = ("sector", "bucket", "cluster", "none")


def make_flow(
    bonds: pd.DataFrame, calendar: pd.DataFrame, cfg: FlowConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """Lines on trading days: ``day, basket, bond_id, side, notional`` and the hidden theme.

    A basket starts from a random seed bond and a theme. With probability ``q`` (drawn per
    basket) each further line shares the seed's theme value: its sector, its maturity bucket
    or its latent cluster; the remaining lines are drawn from the whole universe. A bond
    appears at most once per basket. Sides follow a per-basket buy share drawn from
    ``Beta(a, a)``, so most lists lean one way and some are mixed. Single-line trades use
    ``basket = -1``.
    """
    n_bonds = len(bonds)
    values = {
        "sector": bonds["sector"].to_numpy(),
        "bucket": bonds["bucket"].to_numpy(),
        "cluster": bonds["true_cluster"].to_numpy(),
    }
    pools = {theme: _pools(v) for theme, v in values.items()}
    p_theme = np.array([cfg.theme_sector, cfg.theme_bucket, cfg.theme_cluster])
    p_theme = np.r_[p_theme, 1.0 - p_theme.sum()]
    low, high = cfg.basket_size

    days, baskets, bond_ids, sides, themes = [], [], [], [], []
    next_basket = 0
    for day in calendar.loc[calendar["split"] != "history", "day"].to_numpy():
        for _ in range(rng.poisson(cfg.baskets_per_day)):
            size = int(rng.integers(low, high + 1))
            theme = THEMES[rng.choice(len(THEMES), p=p_theme)]
            q = rng.uniform(*cfg.concentration)
            members = _members(int(rng.integers(n_bonds)), size, theme, q, values, pools, rng)
            buy_share = rng.beta(cfg.buy_share_beta, cfg.buy_share_beta)
            days.append(np.full(size, day))
            baskets.append(np.full(size, next_basket))
            bond_ids.append(members)
            sides.append(np.where(rng.random(size) < buy_share, 1, -1))
            themes.append(np.full(size, theme))
            next_basket += 1
        n_single = rng.poisson(cfg.singles_per_day)
        days.append(np.full(n_single, day))
        baskets.append(np.full(n_single, -1))
        bond_ids.append(rng.integers(n_bonds, size=n_single))
        sides.append(np.where(rng.random(n_single) < 0.5, 1, -1))
        themes.append(np.full(n_single, "single"))

    n = sum(len(d) for d in days)
    notional = cfg.notional_median * np.exp(rng.normal(0.0, cfg.notional_sigma, n))
    return pd.DataFrame(
        {
            "day": np.concatenate(days),
            "basket": np.concatenate(baskets),
            "bond_id": np.concatenate(bond_ids),
            "side": np.concatenate(sides).astype(np.int8),
            "notional": np.clip(notional, *cfg.notional_clip),
            "true_theme": np.concatenate(themes),
        }
    )


def _pools(values: np.ndarray) -> dict[int, np.ndarray]:
    return {int(v): np.flatnonzero(values == v) for v in np.unique(values)}


def _members(
    seed: int,
    size: int,
    theme: str,
    q: float,
    values: dict[str, np.ndarray],
    pools: dict[str, dict[int, np.ndarray]],
    rng: np.random.Generator,
) -> np.ndarray:
    chosen = [seed]
    n_bonds = values["sector"].size
    if theme != "none":
        pool = pools[theme][int(values[theme][seed])]
        pool = pool[pool != seed]
        k = min(int(rng.binomial(size - 1, q)), pool.size)
        chosen.extend(rng.choice(pool, size=k, replace=False).tolist())
    free = np.ones(n_bonds, dtype=bool)
    free[chosen] = False
    rest = rng.choice(np.flatnonzero(free), size=size - len(chosen), replace=False)
    return np.r_[np.asarray(chosen), rest]
