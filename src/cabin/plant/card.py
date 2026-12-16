"""The world card: what was planted, how strong it is, and what is observable.

The card answers the questions to settle before training any model:

* signal budget: how much of the cost variance each planted part explains, and how much
  of the composition effect varies *within* baskets (what basket-level models cannot see);
* learnability: how much of the effect a linear model on hand-built features recovers;
* observability: whether the latent cluster is visible through co-trading and co-movement,
  and whether the market series reveal the regime;
* oracle: the noise floor, which no model can beat.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cabin.plant.features import basket_features
from cabin.plant.relations import chance_purity, co_movement, co_trade, purity_at_k, structure
from cabin.plant.world import World

SPLITS = ("train", "val", "test")


def card(world: World) -> dict[str, Any]:
    t = world.trades
    in_basket = t["basket"] >= 0
    pf = t[in_basket]
    cost = world.config.cost
    labels = world.bonds["true_cluster"].to_numpy()

    def share(part: pd.Series) -> float:
        return float(part.var() / pf["y"].var())

    within = pf["true_effect"] - pf.groupby("basket")["true_effect"].transform("mean")
    features = basket_features(t, world.bonds)
    latent = [f"true_effect_{term.name}" for term in cost.terms if term.on == "cluster"]
    train = (t["split"] == "train") & in_basket
    test = (t["split"] == "test") & in_basket

    return {
        "world": world.config.name,
        "description": world.config.description,
        "seed": world.seed,
        "size": {
            "bonds": len(world.bonds),
            "twin_pairs": int((world.bonds["true_twin"] >= 0).sum() // 2),
            "days": world.market["split"].value_counts().reindex(("history", *SPLITS)).to_dict(),
            "stress_days": world.market.groupby("split")["true_regime"]
            .sum()
            .reindex(SPLITS)
            .to_dict(),
            "basket_lines": pf["split"].value_counts().reindex(SPLITS).to_dict(),
            "single_lines": t.loc[~in_basket, "split"].value_counts().reindex(SPLITS).to_dict(),
            "baskets": pf.groupby("split")["basket"].nunique().reindex(SPLITS).to_dict(),
            "mean_basket_size": float(pf.groupby("basket").size().mean()),
        },
        "signal": {
            "sd_y": float(pf["y"].std()),
            "effect_share": share(pf["true_effect"]),
            "base_share": share(pf["true_base"]),
            "noise_share": share(pf["true_noise"]),
            "sd_effect": float(pf["true_effect"].std()),
            "within_basket_share": float(within.var() / pf["true_effect"].var())
            if pf["true_effect"].var() > 0
            else np.nan,
            "sd_by_term": {
                term.name: float(pf[f"true_effect_{term.name}"].std()) for term in cost.terms
            },
        },
        "learnability": {
            "effect_r2_linear_handbuilt": _ridge_r2(features, t["true_effect"], train, test),
            "latent_r2_linear_handbuilt": _ridge_r2(features, t[latent].sum(axis=1), train, test)
            if latent
            else np.nan,
        },
        "observability": {
            "cluster_purity_at_10": {
                "chance": chance_purity(labels),
                "same_sector": purity_at_k(structure(world.bonds)["sector"].astype(float), labels),
                "co_trade": purity_at_k(co_trade(t, len(world.bonds)), labels),
                "co_movement": purity_at_k(co_movement(world.marks, world.market), labels),
            },
            "regime_auc": _regime_auc(world),
            "amplification_ceiling": _amplification_ceiling(world),
        },
        "oracle": {
            "noise_bps": cost.noise_bps,
            "rmse_by_split": {
                s: float(
                    np.sqrt(
                        np.mean(
                            (t.loc[t["split"] == s, "y"] - t.loc[t["split"] == s, "true_mean"]) ** 2
                        )
                    )
                )
                for s in SPLITS
            },
        },
    }


def to_markdown(c: dict[str, Any]) -> str:
    size, signal, learn, obs = c["size"], c["signal"], c["learnability"], c["observability"]
    purity = obs["cluster_purity_at_10"]
    lines = [
        f"# PLANT world {c['world']} (seed {c['seed']})",
        "",
        c["description"],
        "",
        "## Size",
        "",
        "| | history | train | val | test |",
        "|---|---|---|---|---|",
        "| days | " + " | ".join(str(size["days"][k]) for k in ("history", *SPLITS)) + " |",
        "| stress days | - | " + " | ".join(str(size["stress_days"][k]) for k in SPLITS) + " |",
        "| baskets | - | " + " | ".join(str(size["baskets"][k]) for k in SPLITS) + " |",
        "| basket lines | - | " + " | ".join(str(size["basket_lines"][k]) for k in SPLITS) + " |",
        "| single lines | - | " + " | ".join(str(size["single_lines"][k]) for k in SPLITS) + " |",
        "",
        f"{size['bonds']} bonds, {size['twin_pairs']} twin pairs, "
        f"mean basket size {size['mean_basket_size']:.1f}.",
        "",
        "## Signal budget (basket lines)",
        "",
        "| sd(y) | effect share | base share | noise share | sd(effect) | within-basket share |",
        "|---|---|---|---|---|---|",
        f"| {signal['sd_y']:.2f} | {signal['effect_share']:.3f} | {signal['base_share']:.3f} "
        f"| {signal['noise_share']:.3f} | {signal['sd_effect']:.2f} "
        f"| {_f(signal['within_basket_share'])} |",
        "",
        "Shares are fractions of var(y); the within-basket share is the fraction of the effect's",
        "variance left after removing basket means.",
        "",
    ]
    if signal["sd_by_term"]:
        lines += ["| term | sd (bps) |", "|---|---|"]
        lines += [f"| {name} | {sd:.2f} |" for name, sd in signal["sd_by_term"].items()]
        lines.append("")
    lines += [
        "## Learnability",
        "",
        f"Linear model on hand-built basket features, fit on train, R^2 on test: "
        f"effect {_f(learn['effect_r2_linear_handbuilt'])}, "
        f"latent part {_f(learn['latent_r2_linear_handbuilt'])}.",
        "",
        "## Observability",
        "",
        "Latent cluster purity of each bond's 10 strongest relations (training period only):",
        "",
        "| chance | same sector | co-trade | co-movement |",
        "|---|---|---|---|",
        f"| {purity['chance']:.3f} | {purity['same_sector']:.3f} | {purity['co_trade']:.3f} "
        f"| {purity['co_movement']:.3f} |",
        "",
        "Regime AUC of each market series (trading days): "
        + ", ".join(f"{k} {v['auc']:.2f} ({v['role']})" for k, v in obs["regime_auc"].items())
        + f". Recoverable stress amplification from same-day signals: "
        f"{obs['amplification_ceiling']:.2f}.",
        "",
        "## Oracle",
        "",
        "RMSE of the true mean against y, the noise floor "
        f"(planted noise sd {c['oracle']['noise_bps']:.2f}): "
        + ", ".join(f"{k} {v:.2f}" for k, v in c["oracle"]["rmse_by_split"].items())
        + ".",
        "",
    ]
    return "\n".join(lines)


def _ridge_r2(
    features: pd.DataFrame,
    target: pd.Series,
    train: pd.Series,
    test: pd.Series,
    alpha: float = 1e-3,
) -> float:
    x, y = features.to_numpy(), target.to_numpy()
    mu, sd = x[train].mean(axis=0), x[train].std(axis=0)
    sd[sd == 0] = 1.0
    z = np.c_[np.ones(len(x)), (x - mu) / sd]
    a = z[train]
    coef = np.linalg.solve(a.T @ a + alpha * len(a) * np.eye(a.shape[1]), a.T @ y[train])
    resid = y[test] - z[test] @ coef
    total = y[test] - y[test].mean()
    return float(1.0 - (resid @ resid) / (total @ total)) if total @ total > 0 else np.nan


def _regime_auc(world: World) -> dict[str, dict[str, Any]]:
    m = world.market[world.market["split"] != "history"]
    z = m["true_regime"].to_numpy().astype(bool)
    out = {}
    for column, role in zip(
        [c for c in m.columns if c.startswith("mkt_")], world.market_roles, strict=True
    ):
        ranks = m[column].rank().to_numpy()
        auc = (ranks[z].sum() - z.sum() * (z.sum() + 1) / 2) / (z.sum() * (~z).sum())
        out[column] = {"role": role, "auc": float(auc)}
    return out


def _amplification_ceiling(world: World) -> float:
    """The stress/calm effect ratio an ideal model could recover from same-day signals.

    The regime is hidden; with noisy signals even the Bayes posterior is unsure on some days,
    which caps the recoverable amplification below the planted one.
    """
    cfg, cost = world.config.market, world.config.cost
    prior = cfg.p_enter_stress / (cfg.p_enter_stress + cfg.p_exit_stress)
    m = world.market[world.market["split"] == "test"]
    signals = [c for c, r in zip(_mkt(m), world.market_roles, strict=True) if r == "signal"]
    if not signals or cost.stress_amplification == 1.0:
        return float(cost.stress_amplification)
    x = m[signals].to_numpy()
    log_odds = np.log(prior / (1 - prior)) + (
        ((x + prior) ** 2).sum(1) - ((x - (1 - prior)) ** 2).sum(1)
    ) / (2 * cfg.signal_noise**2)
    p = 1.0 / (1.0 + np.exp(-log_odds))
    kappa = 1.0 + (cost.stress_amplification - 1.0) * p
    z = m["true_regime"].to_numpy().astype(bool)
    return float(kappa[z].mean() / kappa[~z].mean())


def _mkt(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c.startswith("mkt_")]


def _f(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"
