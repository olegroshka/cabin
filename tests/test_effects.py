import numpy as np
import pytest

import cabin.plant.effects as effects
from cabin.plant.effects import hinge, loo_share


def brute_force(basket, weight, values, length=0.0, side=None):
    """The definition, one line at a time."""
    out = np.zeros(len(basket))
    for i in range(len(basket)):
        if basket[i] < 0:
            continue
        num = den = 0.0
        for j in range(len(basket)):
            if j == i or basket[j] != basket[i]:
                continue
            if length == 0:
                k = float(values[i] == values[j])
            else:
                k = np.exp(-abs(values[i] - values[j]) / length)
            if side is not None:
                k *= side[i] * side[j]
            num += weight[j] * k
            den += weight[j]
        out[i] = num / den if den > 0 else 0.0
    return out


@pytest.fixture
def lines():
    rng = np.random.default_rng(0)
    n = 300
    return {
        "basket": rng.integers(-1, 25, size=n),
        "weight": rng.uniform(0.5, 3.0, size=n),
        "category": rng.integers(0, 4, size=n),
        "continuous": rng.uniform(0.0, 3.0, size=n),
        "side": rng.choice([-1, 1], size=n),
    }


@pytest.mark.parametrize("netted", [False, True])
@pytest.mark.parametrize("length", [0.0, 0.7])
def test_loo_share_matches_definition(lines, netted, length):
    values = lines["category"] if length == 0 else lines["continuous"]
    side = lines["side"] if netted else None
    got = loo_share(lines["basket"], lines["weight"], values, length=length, side=side)
    want = brute_force(lines["basket"], lines["weight"], values, length, side)
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_chunking_does_not_change_the_result(lines, monkeypatch):
    args = (lines["basket"], lines["weight"], lines["category"])
    full = loo_share(*args, side=lines["side"])
    monkeypatch.setattr(effects, "_BLOCK", 1)
    np.testing.assert_allclose(loo_share(*args, side=lines["side"]), full)


def test_line_order_does_not_matter(lines):
    order = np.random.default_rng(1).permutation(len(lines["basket"]))
    args = (lines["basket"], lines["weight"], lines["category"])
    full = loo_share(*args, side=lines["side"])
    shuffled = loo_share(*(a[order] for a in args), side=lines["side"][order])
    np.testing.assert_allclose(shuffled, full[order])


def test_the_line_itself_never_counts():
    basket, weight, values = np.array([0, 0, 0]), np.array([100.0, 1.0, 1.0]), np.array([0, 1, 1])
    share = loo_share(basket, weight, values)
    assert share[0] == 0.0  # no other line shares its value; its own weight is irrelevant
    assert share[1] == pytest.approx(1.0 / 101.0)


def test_single_lines_and_one_line_baskets_get_zero():
    share = loo_share(np.array([-1, 0, 1, 1]), np.ones(4), np.zeros(4))
    np.testing.assert_array_equal(share, [0.0, 0.0, 1.0, 1.0])


def test_hinge():
    np.testing.assert_allclose(
        hinge(np.array([-0.5, 0.0, 0.25, 0.5, 1.0]), 0.25), [0, 0, 0, 1 / 3, 1]
    )
