"""Evaluate a fitted model on a world: prediction error and every probe.

A model's estimated composition effect for a line is ``predict(line in basket) -
predict(line alone)``. Ground truth is read here, after fitting, and never by the model.

* ``prediction``  RMSE on test lines (all, basket lines, single lines) and the noise floor;
* ``effect``      held-out test baskets: corr, within-basket corr, slope, with intervals;
* ``twin``        twin swap: does the prediction move when only the latent cluster changes?
* ``regime``      the same baskets on a calm and a stress day: estimated amplification;
* ``dose``        sector-concentration sweep, ``netting``: opposite-side sweep.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cabin.models import Predictor
from cabin.plant import probes
from cabin.plant.metrics import basket_bootstrap, effect_metrics
from cabin.plant.world import World


def estimated_effect(model: Predictor, lines: pd.DataFrame) -> np.ndarray:
    return model.predict(lines) - model.predict(probes.as_singletons(lines))


def evaluate(
    model: Predictor, world: World, n_boot: int = 2000
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Metrics, and the probe rows (anchors only) with estimates, for figures."""
    t = world.trades
    test = t[t["split"] == "test"]
    pred = model.predict(test)
    in_basket = (test["basket"] >= 0).to_numpy()
    y, truth = test["y"].to_numpy(), test["true_mean"].to_numpy()
    out: dict[str, Any] = {
        "prediction": {
            "rmse": _rmse(pred, y),
            "rmse_basket": _rmse(pred[in_basket], y[in_basket]),
            "rmse_single": _rmse(pred[~in_basket], y[~in_basket]),
            "rmse_vs_truth": _rmse(pred, truth),
            "noise_floor": _rmse(truth, y),
        }
    }
    rows = []

    held = probes.held_out(world)
    held["est_effect"] = estimated_effect(model, held)
    out["effect"] = _effect_summary(held, n_boot)
    rows.append(held)

    twin = probes.twin_swap(world)
    twin["pred"] = model.predict(twin)
    original = twin[twin["condition"] == "original"].set_index("unit").sort_index()
    swapped = twin[twin["condition"] == "swapped"].set_index("unit").sort_index()
    true_change = (swapped["true_mean"] - original["true_mean"]).to_numpy()
    est_change = (swapped["pred"] - original["pred"]).to_numpy()
    out["twin"] = {
        **_paired(true_change, est_change),
        "sensitivity": float(est_change.std() / true_change.std())
        if true_change.std() > _NO_RESPONSE
        else np.nan,
    }
    rows.append(twin.assign(est_effect=np.nan))

    regime = probes.regime_swap(world)
    regime["est_effect"] = estimated_effect(model, regime)
    calm = regime[regime["condition"] == "calm"].set_index("unit").sort_index()
    stress = regime[regime["condition"] == "stress"].set_index("unit").sort_index()
    out["regime"] = {
        "true_amplification": _through_origin(calm["true_effect"], stress["true_effect"]),
        "est_amplification": _through_origin(calm["est_effect"], stress["est_effect"]),
        "stress_effect": effect_metrics(
            stress["true_effect"], stress["est_effect"], stress["basket"]
        ),
    }
    rows.append(regime)

    for name, make in (("dose", probes.dose_response), ("netting", probes.netting)):
        frame = make(world)
        frame["est_effect"] = estimated_effect(model, frame)
        anchors = frame[frame["anchor"]]
        out[name] = _paired(anchors["true_effect"].to_numpy(), anchors["est_effect"].to_numpy())
        rows.append(anchors)

    columns = [
        "probe",
        "unit",
        "condition",
        "level",
        "anchor",
        "basket",
        "true_effect",
        "true_mean",
        "est_effect",
    ]
    table = pd.concat([r.reindex(columns=[*columns, "pred"]) for r in rows], ignore_index=True)
    return out, table


def concept_recovery(z: np.ndarray, concept: np.ndarray, k: int = 10) -> dict[str, float]:
    """How well a bond embedding carries a hidden concept (here, the latent cluster).

    ``purity``: share of each bond's ``k`` nearest neighbours (cosine) with the same concept;
    ``chance``: the purity of a random embedding; ``linear``: accuracy of a least-squares
    one-vs-rest classifier, five-fold cross-validated.
    """
    z = np.asarray(z, dtype=np.float64)
    unit = z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-12)
    sim = unit @ unit.T
    np.fill_diagonal(sim, -np.inf)
    neighbours = np.argsort(-sim, axis=1)[:, :k]
    counts = np.bincount(concept)
    chance = float(((counts * (counts - 1)).sum()) / (len(concept) * (len(concept) - 1)))
    x = np.c_[z, np.ones(len(z))]
    y = np.eye(concept.max() + 1)[concept]
    fold = np.random.default_rng(0).integers(5, size=len(z))
    hits = 0
    for f in range(5):
        train, test = fold != f, fold == f
        w = np.linalg.solve(
            x[train].T @ x[train] + 1e-2 * np.eye(x.shape[1]), x[train].T @ y[train]
        )
        hits += int(((x[test] @ w).argmax(1) == concept[test]).sum())
    return {
        "purity": float((concept[neighbours] == concept[:, None]).mean()),
        "chance": chance,
        "linear": hits / len(z),
        "dim": int(z.shape[1]),
    }


def _effect_summary(frame: pd.DataFrame, n_boot: int) -> dict[str, float]:
    true, est, basket = frame["true_effect"], frame["est_effect"], frame["basket"]
    return {
        **effect_metrics(true, est, basket),
        **basket_bootstrap(true, est, basket, n_boot=n_boot),
        "sd_est": float(est.std()),
        "sd_true": float(true.std()),
        "mean_abs_est": float(est.abs().mean()),
    }


_NO_RESPONSE = 1e-6  # bps: changes below this are floating-point noise, not a response


def _paired(true: np.ndarray, est: np.ndarray) -> dict[str, float]:
    flat = true.std() < _NO_RESPONSE or est.std() < _NO_RESPONSE
    return {
        "corr": np.nan if flat else float(np.corrcoef(true, est)[0, 1]),
        "slope": float(np.cov(true, est, bias=True)[0, 1] / true.var())
        if true.var() > 0
        else np.nan,
        "rmse": _rmse(est, true),
    }


def _through_origin(x: pd.Series, y: pd.Series) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(x @ y / (x @ x)) if x @ x > 0 else np.nan


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
