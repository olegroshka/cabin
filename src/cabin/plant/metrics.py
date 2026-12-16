"""How well an estimated composition effect matches the planted one.

* ``corr``    correlation of estimated and true effects over lines;
* ``within``  the same after removing each basket's mean from both, i.e. how well the model
              ranks lines *within* a basket. A model that only learns a basket-level offset
              scores 0 here however well it does on ``corr``;
* ``slope``   OLS slope of estimate on truth: 1 means the effect has the right size;
* ``rmse``    root mean squared error of the effect, bps.

Intervals resample whole baskets (lines within a basket are not independent).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_FLAT = 1e-9  # an estimate with less variance than this carries no ranking


def effect_metrics(true: np.ndarray, est: np.ndarray, basket: np.ndarray) -> dict[str, float]:
    true, est = np.asarray(true, dtype=float), np.asarray(est, dtype=float)
    codes = pd.factorize(basket)[0]
    tw, ew = _demean(true, codes), _demean(est, codes)
    var_true = true.var()
    return {
        "n": float(true.size),
        "corr": _corr(true, est),
        "within": _corr(tw, ew),
        "slope": float(np.cov(true, est, bias=True)[0, 1] / var_true) if var_true > 0 else np.nan,
        "rmse": float(np.sqrt(np.mean((est - true) ** 2))),
    }


def basket_bootstrap(
    true: np.ndarray,
    est: np.ndarray,
    basket: np.ndarray,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> dict[str, float]:
    """Percentile intervals for ``corr`` and ``within`` from resampling baskets.

    Works on per-basket sufficient statistics, so each replicate costs one matrix product.
    """
    true, est = np.asarray(true, dtype=float), np.asarray(est, dtype=float)
    codes = pd.factorize(basket)[0]
    n_baskets = codes.max() + 1

    def sums(values: np.ndarray) -> np.ndarray:
        return np.bincount(codes, weights=values, minlength=n_baskets)

    n = sums(np.ones_like(true))
    stats = np.stack(
        [n, sums(true), sums(est), sums(true * true), sums(est * est), sums(true * est)]
    )
    tw, ew = _demean(true, codes), _demean(est, codes)
    within = np.stack([sums(tw * tw), sums(ew * ew), sums(tw * ew)])

    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n_baskets, np.full(n_baskets, 1.0 / n_baskets), size=n_boot)
    nn, st, se, stt, see, ste = (counts @ stats.T).T
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = (ste - st * se / nn) / np.sqrt((stt - st**2 / nn) * (see - se**2 / nn))
        wtt, wee, wte = (counts @ within.T).T
        within_corr = wte / np.sqrt(wtt * wee)
    if true.var() < _FLAT or est.var() < _FLAT:
        corr[:] = np.nan
    if tw.var() < _FLAT or ew.var() < _FLAT:
        within_corr[:] = np.nan
    q = 100 * np.array([(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    corr_lo, corr_hi = _percentiles(corr, q)
    within_lo, within_hi = _percentiles(within_corr, q)
    return {"corr_lo": corr_lo, "corr_hi": corr_hi, "within_lo": within_lo, "within_hi": within_hi}


def prediction_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)
    return {"rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err)))}


def _percentiles(values: np.ndarray, q: np.ndarray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.nan, np.nan
    lo, hi = np.percentile(finite, q)
    return float(lo), float(hi)


def _demean(values: np.ndarray, codes: np.ndarray) -> np.ndarray:
    means = np.bincount(codes, weights=values) / np.bincount(codes)
    return values - means[codes]


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.var() < _FLAT or b.var() < _FLAT:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])
