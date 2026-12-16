import numpy as np
import pytest

from cabin.plant.metrics import basket_bootstrap, effect_metrics


@pytest.fixture
def effects():
    rng = np.random.default_rng(0)
    basket = np.repeat(np.arange(30), 8)
    true = rng.normal(size=basket.size) + rng.normal(size=30)[basket]
    est = true + rng.normal(scale=0.7, size=basket.size)
    return true, est, basket


def test_a_perfect_estimate(effects):
    true, _, basket = effects
    m = effect_metrics(true, true, basket)
    assert m["corr"] == pytest.approx(1) and m["within"] == pytest.approx(1)
    assert m["slope"] == pytest.approx(1) and m["rmse"] == pytest.approx(0)


def test_within_ignores_basket_offsets_and_flat_estimates_score_nothing(effects):
    true, est, basket = effects
    shifted = est + np.random.default_rng(1).normal(scale=5.0, size=30)[basket]
    assert effect_metrics(true, shifted, basket)["within"] == pytest.approx(
        effect_metrics(true, est, basket)["within"]
    )
    basket_means = (np.bincount(basket, weights=true) / np.bincount(basket))[basket]
    m = effect_metrics(true, basket_means, basket)
    assert m["corr"] > 0.5 and np.isnan(m["within"])


def test_bootstrap_matches_explicit_resampling(effects):
    true, est, basket = effects
    n_boot = 200
    got = basket_bootstrap(true, est, basket, n_boot=n_boot, seed=7)

    rng = np.random.default_rng(7)
    counts = rng.multinomial(30, np.full(30, 1 / 30), size=n_boot)
    corr, within = [], []
    for row in counts:
        picks = np.repeat(np.arange(30), row)
        idx = np.concatenate([np.flatnonzero(basket == b) for b in picks])
        labels = np.repeat(np.arange(picks.size), [np.sum(basket == b) for b in picks])
        m = effect_metrics(true[idx], est[idx], labels)
        corr.append(m["corr"])
        within.append(m["within"])
    assert got["corr_lo"] == pytest.approx(np.percentile(corr, 2.5))
    assert got["corr_hi"] == pytest.approx(np.percentile(corr, 97.5))
    assert got["within_lo"] == pytest.approx(np.percentile(within, 2.5))
    assert got["within_hi"] == pytest.approx(np.percentile(within, 97.5))
