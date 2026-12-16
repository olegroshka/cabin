import numpy as np
import pandas as pd

from cabin.plant.relations import chance_purity, co_movement, co_trade, purity_at_k


def test_co_trade_counts_shared_training_baskets():
    trades = pd.DataFrame(
        {
            "basket": [0, 0, 0, 1, 1, -1, 2, 2],
            "bond_id": [0, 1, 2, 0, 1, 3, 2, 3],
            "split": ["train"] * 6 + ["test"] * 2,
        }
    )
    counts = co_trade(trades, n_bonds=4)
    assert counts[0, 1] == counts[1, 0] == 2
    assert counts[0, 2] == counts[1, 2] == 1
    assert counts[2, 3] == 0  # their only shared basket is in the test split
    assert np.all(np.diag(counts) == 0)


def test_co_trade_ignores_validation_and_test(make_world):
    w = make_world("W3")
    t = w.trades.copy()
    later = t["split"].isin(["val", "test"])
    t.loc[later, "bond_id"] = np.random.default_rng(0).permutation(
        t.loc[later, "bond_id"].to_numpy()
    )
    np.testing.assert_array_equal(co_trade(t, len(w.bonds)), co_trade(w.trades, len(w.bonds)))


def test_co_movement_ignores_validation_and_test(make_world):
    w = make_world("W3")
    marks = w.marks.copy()
    later = marks["day"].isin(w.days("val", "test"))
    marks.loc[later, "ret_bps"] = 0.0
    np.testing.assert_array_equal(co_movement(marks, w.market), co_movement(w.marks, w.market))


def test_purity():
    labels = np.repeat([0, 1], 5)
    blocks = (labels[:, None] == labels[None, :]).astype(float)
    np.fill_diagonal(blocks, 0.0)
    assert purity_at_k(blocks, labels, k=3) == 1.0
    assert purity_at_k(1.0 - blocks - np.eye(10), labels, k=3) == 0.0
    assert chance_purity(labels) == 40 / 90
