import numpy as np
import pandas as pd
import pytest
import torch

from cabin.data import ObservedWorld
from cabin.evaluate import evaluate
from cabin.experiment import run, summarize
from cabin.graph import build_graph
from cabin.models import NET_MODELS, Oracle, make_model
from cabin.models.cabin import NetConfig, SimilarityShares
from cabin.models.fit import Lines, NetPredictor, TrainConfig
from cabin.models.layers import Batch
from cabin.plant import probes

OPERATORS = ["none", "pool", "attention", "interaction"]


def _untrained(world, basket, relations="none", context="concat"):
    """A randomly initialised model behind the predict interface."""
    cfg = NetConfig(basket=basket, relations=relations, context=context, embedding_steps=20)
    predictor = NetPredictor("untrained", cfg, TrainConfig(epochs=0, device="cpu"))
    return predictor.build(ObservedWorld.from_world(world))


@pytest.fixture(scope="module")
def frame(make_world):
    world = make_world("W5")
    return world, probes.held_out(world)


def test_similarity_shares_match_their_definition():
    torch.manual_seed(0)
    heads, dim = 3, 4
    op = SimilarityShares(hidden=8, heads=heads, dim=dim, leave_one_out=True, risk_weighted=True)
    z = torch.randn(7, 8)
    side = torch.tensor([1.0, -1, 1, 1, -1, 1, 1])
    weight = torch.tensor([1.0, 2, 3, 4, 5, 6, 7])
    baskets = [[0, 1, 2, 3], [4, 5]]  # line 6 trades alone
    batch = Batch(
        bond=torch.zeros(7, dtype=torch.long),
        line=torch.zeros(7, 3),
        day=torch.zeros(7, dtype=torch.long),
        side=side,
        weight=weight,
        in_basket=torch.tensor([1.0, 1, 1, 1, 1, 1, 0]),
        index=torch.tensor([[0, 1, 2, 3], [4, 5, -1, -1]]),
    )
    with torch.no_grad():
        out = op(z, z, batch)
        e = op.norm(z)
        q = op.query(e).view(7, heads, dim)
        k = op.key(e).view(7, heads, dim)
    for members in baskets:
        for i in members:
            rest = [j for j in members if j != i]
            total = sum(weight[j] for j in rest)
            for h in range(heads):
                sim = {j: torch.sigmoid(q[i, h] @ k[j, h] / dim**0.5) for j in rest}
                share = sum(weight[j] * sim[j] for j in rest) / total
                net = side[i] * sum(weight[j] * side[j] * sim[j] for j in rest) / total
                assert out[i, h] == pytest.approx(float(share), abs=1e-5)
                assert out[i, heads + h] == pytest.approx(float(net), abs=1e-5)
    assert torch.all(out[6] == 0)


@pytest.mark.parametrize("basket", OPERATORS)
def test_predictions_ignore_line_order(frame, basket):
    world, lines = frame
    model = _untrained(world, basket)
    order = np.random.default_rng(0).permutation(len(lines))
    np.testing.assert_allclose(
        model.predict(lines.iloc[order]), model.predict(lines)[order], atol=1e-4
    )


@pytest.mark.parametrize("basket", OPERATORS)
def test_baskets_do_not_leak_into_each_other(frame, basket):
    world, lines = frame
    model = _untrained(world, basket, relations="graph")
    model.model.eval()  # no dropout: the comparison must be deterministic
    encoded = Lines(model.features, lines, "cpu")
    together, apart = np.empty(len(lines)), np.empty(len(lines))
    with torch.no_grad():
        for batch, pos in encoded.batches(100_000):
            together[pos] = model.model(batch).numpy()
        for batch, pos in encoded.batches(1):  # one basket per batch
            apart[pos] = model.model(batch).numpy()
    np.testing.assert_allclose(together, apart, atol=1e-5)


@pytest.mark.parametrize("basket", OPERATORS)
def test_a_batch_of_single_lines_only(make_world, basket):
    world = make_world("W5")
    test = world.trades[world.trades["split"] == "test"]
    singles = test[test["basket"] < 0].head(30)
    model = _untrained(world, basket)
    np.testing.assert_allclose(
        model.predict(singles), model.predict(probes.as_singletons(singles)), atol=1e-6
    )
    model.model.train()  # and in training mode, through the backward pass
    batch, _ = next(Lines(model.features, singles, "cpu").batches(1000))
    model.model(batch).sum().backward()


@pytest.mark.parametrize("basket", OPERATORS)
def test_a_one_line_basket_is_a_single_line_trade(frame, basket):
    world, lines = frame
    model = _untrained(world, basket, context="film")
    first = lines.drop_duplicates("basket").head(20)
    np.testing.assert_allclose(
        model.predict(first), model.predict(probes.as_singletons(first)), atol=1e-5
    )


@pytest.mark.parametrize("relations", ["none", "jepa", "graph"])
def test_only_relations_tell_twins_apart(make_world, relations):
    world = make_world("W3")
    twin = probes.twin_swap(world)
    pred = _untrained(world, "interaction", relations=relations).predict(twin)
    original = pred[(twin["condition"] == "original").to_numpy()]
    swapped = pred[(twin["condition"] == "swapped").to_numpy()]
    assert np.allclose(original, swapped, atol=1e-4) == (relations == "none")


def test_graph_reads_the_training_period_only(make_world):
    world = make_world("W3")
    obs = ObservedWorld.from_world(world)
    later_trades = obs.trades["split"].isin(["val", "test"])
    later_marks = obs.marks["day"].isin(world.days("val", "test"))
    trades = obs.trades.copy()
    trades.loc[later_trades, "bond_id"] = trades.loc[later_trades, "bond_id"].to_numpy()[::-1]
    marks = obs.marks.copy()
    marks.loc[later_marks, "ret_bps"] = 0.0
    a = build_graph(obs)
    b = build_graph(ObservedWorld(obs.bonds, obs.market, marks, trades))
    np.testing.assert_array_equal(a.adjacency, b.adjacency)
    np.testing.assert_array_equal(a.encoding, b.encoding)


def test_observed_world_holds_no_truth(make_world):
    obs = ObservedWorld.from_world(make_world("W5"))
    for table in (obs.bonds, obs.market, obs.marks, obs.trades):
        assert not [c for c in table.columns if c.startswith("true_")]


def test_the_oracle_recovers_every_probe_exactly(make_world):
    world = make_world("W5")
    metrics, _ = evaluate(Oracle(world), world, n_boot=50)
    assert metrics["effect"]["within"] == pytest.approx(1.0)
    assert metrics["effect"]["slope"] == pytest.approx(1.0)
    assert metrics["twin"]["corr"] == pytest.approx(1.0)
    assert metrics["regime"]["est_amplification"] == pytest.approx(
        world.config.cost.stress_amplification
    )
    assert metrics["prediction"]["rmse"] == pytest.approx(metrics["prediction"]["noise_floor"])


@pytest.mark.parametrize("name", ["ridge", "ridge_hand", "gbm_hand"])
def test_tabular_models_fit_and_have_no_effect_for_single_lines(make_world, name):
    world = make_world("W2")
    model = make_model(name, world).fit(ObservedWorld.from_world(world))
    test = world.trades[world.trades["split"] == "test"]
    singles = test[test["basket"] < 0]
    np.testing.assert_allclose(model.predict(singles), model.predict(probes.as_singletons(singles)))


@pytest.mark.parametrize("name", list(NET_MODELS))
def test_neural_models_train(make_world, name):
    world = make_world("W5")
    cfg = NetConfig(**{**NET_MODELS[name], "embedding_steps": 20})
    model = NetPredictor(name, cfg, TrainConfig(epochs=2, device="cpu"))
    model.fit(ObservedWorld.from_world(world))
    assert len(model.history) == 2
    assert np.isfinite(model.predict(world.trades.head(50))).all()


def test_a_run_writes_results_that_summarise(tmp_path):
    record = run("W1", 0, "ridge_hand", tmp_path, smoke=True)
    assert (tmp_path / "W1" / "s0" / "ridge_hand" / "metrics.json").exists()
    assert pd.read_parquet(tmp_path / "W1" / "s0" / "ridge_hand" / "probes.parquet").shape[0] > 0
    assert record["effect"]["within"] > 0.5
    assert "| ridge_hand |" in summarize(tmp_path)
