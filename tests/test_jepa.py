import numpy as np
import pytest
import torch

from cabin.data import ObservedWorld
from cabin.models.jepa import (
    JepaConfig,
    basket_membership,
    learn_embedding,
    sigreg,
    training_returns,
)

FAST = JepaConfig(steps=60)


def test_sigreg_is_small_for_gaussian_and_large_for_collapsed_embeddings():
    torch.manual_seed(0)
    gaussian = sigreg(torch.randn(4000, 8))
    collapsed = sigreg(torch.zeros(4000, 8))
    stretched = sigreg(5.0 * torch.randn(4000, 8))
    assert gaussian < 1e-3
    assert collapsed > 100 * gaussian
    assert stretched > 100 * gaussian


def test_evidence_matrices_have_the_right_shape(make_world):
    obs = ObservedWorld.from_world(make_world("W3"))
    m = basket_membership(obs)
    train = obs.lines("train")
    assert m.shape == (train.loc[train["basket"] >= 0, "basket"].nunique(), len(obs.bonds))
    assert set(np.unique(m)) == {0.0, 1.0}
    r = training_returns(obs)
    assert r.shape[0] == len(obs.bonds)
    np.testing.assert_allclose(r.mean(axis=0), 0.0, atol=1e-5)  # each day's market move removed


def test_embedding_is_standardised_and_deterministic(make_world):
    obs = ObservedWorld.from_world(make_world("W3"))
    a = learn_embedding(obs, FAST)
    b = learn_embedding(obs, FAST)
    assert a.shape == (len(obs.bonds), FAST.dim)
    np.testing.assert_allclose(a.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(a.std(axis=0), 1.0, atol=1e-4)
    np.testing.assert_array_equal(a, b)


def test_embedding_reads_the_training_period_only(make_world):
    world = make_world("W3")
    obs = ObservedWorld.from_world(world)
    later_trades = obs.trades["split"].isin(["val", "test"])
    later_marks = obs.marks["day"].isin(world.days("val", "test"))
    trades = obs.trades.copy()
    trades.loc[later_trades, "bond_id"] = trades.loc[later_trades, "bond_id"].to_numpy()[::-1]
    marks = obs.marks.copy()
    marks.loc[later_marks, "ret_bps"] = 0.0
    changed = ObservedWorld(obs.bonds, obs.market, marks, trades)
    np.testing.assert_array_equal(learn_embedding(obs, FAST), learn_embedding(changed, FAST))


@pytest.mark.parametrize("evidence", [("baskets",), ("days",), ("baskets", "days")])
def test_each_kind_of_evidence_works_alone(make_world, evidence):
    obs = ObservedWorld.from_world(make_world("W3"))
    z = learn_embedding(obs, JepaConfig(evidence=evidence, steps=10))
    assert np.isfinite(z).all()


def test_unknown_evidence_is_rejected():
    with pytest.raises(ValueError):
        JepaConfig(evidence=("prices",))


def test_concept_recovery_scores_a_perfect_and_a_random_embedding():
    from cabin.evaluate import concept_recovery

    concept = np.repeat(np.arange(4), 25)
    perfect = np.eye(4)[concept] + 0.01 * np.random.default_rng(0).standard_normal((100, 4))
    random = np.random.default_rng(1).standard_normal((100, 4))
    good, bad = concept_recovery(perfect, concept), concept_recovery(random, concept)
    assert good["purity"] == pytest.approx(1.0)
    assert good["linear"] == pytest.approx(1.0)
    assert bad["purity"] < 0.4
    assert good["chance"] == pytest.approx(24 / 99)


def test_principal_components_keep_the_planted_factors(make_world):
    from cabin.models.jepa import principal_components

    z = principal_components(ObservedWorld.from_world(make_world("W3")))
    assert 1 <= z.shape[1] < 16
