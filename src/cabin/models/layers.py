"""Pieces shared by the neural models: a batch of baskets, a two-layer MLP, and the move
between a flat batch of lines and a ``(baskets, width)`` layout."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn


@dataclass
class Batch:
    """A set of whole baskets and single lines.

    ``index`` lists, per basket, the positions of its lines in the batch (padded with -1).
    """

    bond: Tensor  # (n,) long
    line: Tensor  # (n, n_line)
    day: Tensor  # (n,) long
    side: Tensor  # (n,)
    weight: Tensor  # (n,) DV01 / 1000
    in_basket: Tensor  # (n,) 1 for lines in baskets of two or more
    index: Tensor  # (baskets, max size) long
    y: Tensor | None = None  # (n,) standardised target


def mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


def pad(values: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    """Lines to ``(baskets, width, features)``, zeros in padding, and the padding mask."""
    mask = index >= 0
    padded = values[index.clamp_min(0)]
    return padded * mask.unsqueeze(-1).to(values.dtype), mask


def unpad(padded: Tensor, index: Tensor, n: int) -> Tensor:
    """Back to one row per line; lines outside any basket get zeros."""
    mask = index >= 0
    out = padded.new_zeros(n, padded.shape[-1])
    out[index[mask]] = padded[mask]
    return out
