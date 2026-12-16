import numpy as np
import pandas as pd
import pytest

from cabin.plant import World, WorldConfig, generate, get_world, observed, small, with_overrides

LINE_INPUTS = ["trade_id", "day", "split", "basket", "bond_id", "side", "notional", "dv01"]
BOND_ATTRIBUTES = ["issuer", "sector", "rating", "bucket", "tenor", "duration", "outstanding"]


def test_generation_is_deterministic():
    cfg = small(get_world("W5"))
    a, b = generate(cfg, 11), generate(cfg, 11)
    for table in ("bonds", "market", "marks", "trades"):
        pd.testing.assert_frame_equal(getattr(a, table), getattr(b, table))


def test_worlds_that_differ_in_cost_share_everything_else(make_world):
    a, b = make_world("W2"), make_world("W5")
    pd.testing.assert_frame_equal(a.bonds, b.bonds)
    pd.testing.assert_frame_equal(a.market, b.market)
    pd.testing.assert_frame_equal(a.marks, b.marks)
    pd.testing.assert_frame_equal(a.trades[LINE_INPUTS], b.trades[LINE_INPUTS])
    np.testing.assert_array_equal(a.trades["true_noise"], b.trades["true_noise"])


def test_cluster_alignment_moves_clusters_only():
    cfg = small(get_world("W2"))
    a = generate(cfg, 5)
    b = generate(with_overrides(cfg, ["universe.cluster_sector_alignment=1.0"]), 5)
    pd.testing.assert_frame_equal(a.bonds[BOND_ATTRIBUTES], b.bonds[BOND_ATTRIBUTES])
    single = b.bonds[b.bonds["true_twin"] < 0]
    k = cfg.universe.n_clusters
    np.testing.assert_array_equal(single["true_cluster"], single["sector"] % k)


def test_observed_view_hides_all_truth(make_world):
    w = make_world("W5")
    for table in (w.bonds, w.market, w.marks, w.trades):
        assert not [c for c in observed(table).columns if c.startswith("true_")]
    assert set(observed(w.market).columns) == {"day", "split"} | {f"mkt_{i}" for i in range(4)}


def test_splits_are_chronological_and_cut_whole_days(make_world):
    w = make_world("W2")
    order = ["history", "train", "val", "test"]
    assert w.market["split"].map(order.index).is_monotonic_increasing
    by_day = w.market.set_index("day")["split"]
    np.testing.assert_array_equal(w.trades["split"], by_day.loc[w.trades["day"]].to_numpy())
    assert "history" not in set(w.trades["split"])


def test_baskets_are_well_formed(make_world):
    w = make_world("W2")
    lines = w.trades[w.trades["basket"] >= 0]
    groups = lines.groupby("basket")
    assert (groups["bond_id"].nunique() == groups.size()).all()
    assert (groups["day"].nunique() == 1).all()
    low, high = w.config.flow.basket_size
    assert groups.size().between(low, high).all()


def test_twins_share_every_observed_attribute_and_differ_in_cluster(make_world):
    bonds = make_world("W3").bonds
    twins = bonds[bonds["true_twin"] >= 0]
    partners = bonds.iloc[twins["true_twin"].to_numpy()]
    assert len(twins) > 0
    np.testing.assert_array_equal(partners["true_twin"], twins["bond_id"])
    np.testing.assert_array_equal(
        twins[BOND_ATTRIBUTES].to_numpy(), partners[BOND_ATTRIBUTES].to_numpy()
    )
    assert (twins["true_cluster"].to_numpy() != partners["true_cluster"].to_numpy()).all()


@pytest.mark.parametrize("seed", range(5))
def test_every_trading_split_sees_both_regimes_in_comparable_proportions(seed):
    cfg = get_world("W4")
    market = generate(cfg, seed).market
    target = cfg.market.p_enter_stress / (cfg.market.p_enter_stress + cfg.market.p_exit_stress)
    trading = market[market["split"] != "history"]
    stress = trading.groupby("split")["true_regime"].agg(["sum", "mean"])
    assert (stress["sum"] >= cfg.market.min_stress_days).all()
    assert ((stress["mean"] - target).abs() <= cfg.market.stress_share_band).all()


@pytest.mark.parametrize("name", ["W0", "W1", "W3", "W5"])
def test_cost_decomposes_exactly(make_world, name):
    w = make_world(name)
    t = w.trades
    np.testing.assert_allclose(t["y"], t["true_mean"] + t["true_noise"])
    np.testing.assert_allclose(t["true_mean"], t["true_base"] + t["true_effect"])
    terms = [f"true_effect_{term.name}" for term in w.config.cost.terms]
    np.testing.assert_allclose(t["true_effect"], t[terms].sum(axis=1) if terms else 0.0)
    assert (t.loc[t["basket"] < 0, "true_effect"] == 0).all()
    assert t["true_noise"].std() == pytest.approx(w.config.cost.noise_bps, rel=0.1)


def test_truth_of_the_trades_is_reproducible(make_world):
    w = make_world("W5")
    again = w.truth(w.trades)
    pd.testing.assert_frame_equal(again, w.trades[again.columns])


def test_save_and_load_round_trip(make_world, tmp_path):
    w = make_world("W5")
    loaded = World.load(w.save(tmp_path / "w"))
    assert loaded.config == w.config
    assert loaded.seed == w.seed and loaded.market_roles == w.market_roles
    np.testing.assert_array_equal(loaded.premium, w.premium)
    for table in ("bonds", "market", "marks", "trades"):
        pd.testing.assert_frame_equal(getattr(loaded, table), getattr(w, table))


def test_config_overrides_and_json_round_trip():
    cfg = with_overrides(
        get_world("W2"),
        ["cost.noise_bps=3", "cost.terms.sector_net.beta=7", "flow.basket_size=[5, 9]"],
    )
    assert cfg.cost.noise_bps == 3.0 and isinstance(cfg.cost.noise_bps, float)
    assert next(t for t in cfg.cost.terms if t.name == "sector_net").beta == 7
    assert cfg.flow.basket_size == (5, 9)
    assert WorldConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(KeyError):
        with_overrides(cfg, ["cost.no_such_field=1"])
    with pytest.raises(KeyError):
        with_overrides(cfg, ["cost.terms.no_such_term.beta=1"])
