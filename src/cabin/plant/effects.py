"""Leave-one-out basket shares: the building block of every planted effect.

The same functions compute the simulator's truth, the truth of every probe and the
hand-built features of the practitioner baseline, so the three can never drift apart.
"""

from __future__ import annotations

import numpy as np

from cabin.plant.config import Term

_BLOCK = 4_000_000  # pairwise entries per chunk, bounds memory for any basket size


def basket_index(basket: np.ndarray) -> np.ndarray:
    """Line positions grouped by basket: an ``(n_baskets, max_size)`` matrix padded with -1.

    Lines with ``basket < 0`` are single-line trades and are left out.
    """
    lines = np.flatnonzero(basket >= 0)
    if lines.size == 0:
        return np.empty((0, 0), dtype=np.int64)
    lines = lines[np.argsort(basket[lines], kind="stable")]
    keys = basket[lines]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    sizes = np.diff(np.r_[starts, keys.size])
    row = np.repeat(np.arange(starts.size), sizes)
    col = np.arange(keys.size) - np.repeat(starts, sizes)
    index = np.full((starts.size, sizes.max()), -1, dtype=np.int64)
    index[row, col] = lines
    return index


def loo_share(
    basket: np.ndarray,
    weight: np.ndarray,
    values: np.ndarray,
    *,
    length: float = 0.0,
    side: np.ndarray | None = None,
) -> np.ndarray:
    """Risk-weighted share of the rest of each line's basket that is similar to the line.

    ``x_i = sum_{j != i} w_j k(v_i, v_j) [s_i s_j] / sum_{j != i} w_j``, with ``k`` equality
    when ``length == 0`` and ``exp(-|v_i - v_j| / length)`` otherwise. The side product is
    used when ``side`` is given, which puts ``x`` in ``[-1, 1]``. Single-line trades get 0.
    """
    out = np.zeros(basket.shape[0])
    index = basket_index(basket)
    if index.size == 0:
        return out
    width = index.shape[1]
    diagonal = np.arange(width)
    step = max(1, _BLOCK // (width * width))
    for start in range(0, index.shape[0], step):
        block = index[start : start + step]
        valid = block >= 0
        rows = np.where(valid, block, 0)
        w = np.where(valid, weight[rows], 0.0)
        v = values[rows]
        if length > 0:
            k = np.exp(-np.abs(v[:, :, None] - v[:, None, :]) / length)
        else:
            k = (v[:, :, None] == v[:, None, :]).astype(np.float64)
        if side is not None:
            s = side[rows].astype(np.float64)
            k *= s[:, :, None] * s[:, None, :]
        k[:, diagonal, diagonal] = 0.0
        num = np.einsum("bij,bj->bi", k, w)
        den = w.sum(axis=1, keepdims=True) - w
        share = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        out[block[valid]] = share[valid]
    return out


def hinge(x: np.ndarray, tau: float) -> np.ndarray:
    """``max(0, x - tau) / (1 - tau)``: 0 up to the threshold, 1 at full concentration."""
    return np.maximum(0.0, x - tau) / (1.0 - tau)


def term_contribution(
    term: Term,
    basket: np.ndarray,
    weight: np.ndarray,
    side: np.ndarray,
    attributes: dict[str, np.ndarray],
) -> np.ndarray:
    """A term's cost contribution (bps, before regime amplification) for every line.

    ``attributes`` maps each ``Term.on`` value to a per-line array; tenor is in years.
    """
    values = np.log(attributes["tenor"]) if term.on == "tenor" else attributes[term.on]
    share = loo_share(
        basket, weight, values, length=term.length, side=side if term.netted else None
    )
    return term.beta * hinge(share, term.tau)
