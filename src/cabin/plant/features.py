"""Hand-built basket features: what a practitioner could compute from observed data.

For every categorical attribute, the leave-one-out risk-weighted share of the rest of the
basket that matches the line, and its side-netted version; plus basket size, the line's
own risk share, total basket risk and the side-netted share of the whole rest of the basket.
These feed the strongest fair non-learned baseline and the diagnostics card.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabin.plant.effects import loo_share

ATTRIBUTES = ("sector", "bucket", "rating", "issuer")


def basket_features(lines: pd.DataFrame, bonds: pd.DataFrame) -> pd.DataFrame:
    b = bonds.iloc[lines["bond_id"].to_numpy()]
    basket = lines["basket"].to_numpy()
    weight = lines["dv01"].to_numpy()
    side = lines["side"].to_numpy()

    out: dict[str, np.ndarray] = {}
    for name in ATTRIBUTES:
        values = b[name].to_numpy()
        out[f"share_{name}"] = loo_share(basket, weight, values)
        out[f"net_{name}"] = loo_share(basket, weight, values, side=side)
    out["net_all"] = loo_share(basket, weight, np.zeros(len(lines)), side=side)

    in_basket = basket >= 0
    groups = pd.Series(weight).groupby(basket)
    size = groups.transform("size").to_numpy()
    total = groups.transform("sum").to_numpy()
    out["in_basket"] = in_basket.astype(np.float64)
    out["basket_size"] = np.where(in_basket, size, 0.0)
    out["risk_share"] = np.where(in_basket, weight / total, 0.0)
    out["log_basket_dv01"] = np.where(in_basket, np.log1p(total), 0.0)
    return pd.DataFrame(out, index=lines.index)
