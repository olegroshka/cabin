import numpy as np

from cabin.plant.effects import hinge
from cabin.plant.probes import (
    as_singletons,
    dose_response,
    held_out,
    netting,
    regime_swap,
    twin_swap,
)

BOND_ATTRIBUTES = ["issuer", "sector", "rating", "bucket", "tenor", "duration", "outstanding"]


def _term(world, name):
    return next(t for t in world.config.cost.terms if t.name == name)


def test_held_out_truth_matches_the_simulation(make_world):
    w = make_world("W5")
    probe = held_out(w)
    stored = w.trades.set_index("trade_id").loc[probe["unit"], "true_mean"].to_numpy()
    np.testing.assert_allclose(probe["true_mean"], stored)


def test_dose_response_is_exact_in_the_linear_world(make_world):
    w = make_world("W1")
    probe = dose_response(w, n_anchors=10, size=8)
    anchors = probe[probe["anchor"]]
    assert anchors["unit"].nunique() > 0
    expected = _term(w, "sector").beta * anchors["level"]
    np.testing.assert_allclose(anchors["true_effect_sector"], expected)


def test_netting_sweep_is_exact_in_the_nonlinear_world(make_world):
    w = make_world("W2")
    term = _term(w, "sector_net")
    probe = netting(w, n_anchors=10, size=8)
    anchors = probe[probe["anchor"]]
    expected = term.beta * hinge(1.0 - 2.0 * anchors["level"].to_numpy(), term.tau)
    np.testing.assert_allclose(anchors["true_effect_sector_net"], expected, atol=1e-9)


def test_twin_swap_changes_nothing_a_model_can_see(make_world):
    w = make_world("W3")
    probe = twin_swap(w)
    original = probe[probe["condition"] == "original"].set_index("unit").sort_index()
    swapped = probe[probe["condition"] == "swapped"].set_index("unit").sort_index()
    assert (original["bond_id"] != swapped["bond_id"]).any()
    for column in ("day", "side", "notional", "dv01"):
        np.testing.assert_array_equal(original[column], swapped[column])
    bonds = w.bonds[BOND_ATTRIBUTES].to_numpy()
    np.testing.assert_array_equal(bonds[original["bond_id"]], bonds[swapped["bond_id"]])
    assert (original["true_effect"] != swapped["true_effect"]).any()


def test_twin_swap_is_a_no_op_without_latent_mechanisms(make_world):
    probe = twin_swap(make_world("W2"))
    original = probe[probe["condition"] == "original"].set_index("unit").sort_index()
    swapped = probe[probe["condition"] == "swapped"].set_index("unit").sort_index()
    np.testing.assert_allclose(original["true_mean"], swapped["true_mean"])


def test_regime_swap_scales_the_effect_by_the_amplification(make_world):
    w = make_world("W4")
    probe = regime_swap(w)
    calm = probe[probe["condition"] == "calm"].set_index("unit").sort_index()
    stress = probe[probe["condition"] == "stress"].set_index("unit").sort_index()
    kappa = w.config.cost.stress_amplification
    np.testing.assert_allclose(stress["true_effect"], kappa * calm["true_effect"])
    np.testing.assert_allclose(stress["true_base"], calm["true_base"])


def test_lines_traded_alone_have_no_composition_effect(make_world):
    w = make_world("W5")
    alone = w.truth(as_singletons(twin_swap(w)))
    assert (alone["true_effect"] == 0).all()
