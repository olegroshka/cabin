"""The cost function: noise-free truth for any set of lines, real or counterfactual."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabin.plant.config import CostConfig
from cabin.plant.effects import term_contribution


def dv01(notional: np.ndarray, duration: np.ndarray) -> np.ndarray:
    """Dollar value of one basis point: the risk weight of a line."""
    return notional * duration * 1e-4


def evaluate(
    lines: pd.DataFrame,
    bonds: pd.DataFrame,
    regime: np.ndarray,
    premium: np.ndarray,
    cfg: CostConfig,
) -> pd.DataFrame:
    """Noise-free cost components (bps) for ``lines`` with ``day, basket, bond_id, side,
    notional, dv01``. Returns ``true_base``, ``true_kappa``, ``true_effect`` (the composition
    effect: the line's cost in its basket minus its cost traded alone), one
    ``true_effect_<term>`` column per term, and ``true_mean = true_base + true_effect``."""
    b = bonds.iloc[lines["bond_id"].to_numpy()]
    rating = b["rating"].to_numpy()
    tenor = b["tenor"].to_numpy()
    cluster = b["true_cluster"].to_numpy()
    stress = regime[lines["day"].to_numpy()].astype(np.float64)
    side = lines["side"].to_numpy()

    base = (
        np.asarray(cfg.rating_bps)[rating]
        + cfg.tenor_bps * tenor
        + cfg.size_bps * np.log(lines["notional"].to_numpy() / 1e6)
        - cfg.liquidity_bps * np.log(b["outstanding"].to_numpy() / cfg.liquidity_ref)
        + cfg.sell_bps * (side < 0)
        + premium[cluster]
        + cfg.stress_base_bps * stress
    )
    kappa = 1.0 + (cfg.stress_amplification - 1.0) * stress

    attributes = {name: b[name].to_numpy() for name in ("sector", "bucket", "rating", "issuer")}
    attributes["cluster"] = cluster
    attributes["tenor"] = tenor
    basket = lines["basket"].to_numpy()
    weight = lines["dv01"].to_numpy()
    out = {"true_base": base, "true_kappa": kappa, "true_effect": np.zeros(len(lines))}
    for term in cfg.terms:
        contribution = kappa * term_contribution(term, basket, weight, side, attributes)
        out[f"true_effect_{term.name}"] = contribution
        out["true_effect"] = out["true_effect"] + contribution
    out["true_mean"] = base + out["true_effect"]
    return pd.DataFrame(out, index=lines.index)
