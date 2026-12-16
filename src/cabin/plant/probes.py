"""Probes: counterfactual baskets with exact ground truth.

Every probe returns lines in the trades schema (``day, basket, bond_id, side, notional,
dv01``), probe columns (``probe, unit, condition, level, anchor``) and noise-free truth from
the world's cost function. A model's estimated composition effect for a line is its
prediction for the line in its basket minus its prediction for the same line traded alone
(:func:`as_singletons`); it is compared with ``true_effect``. Measurements are taken on
rows with ``anchor`` set; ``unit`` pairs rows across conditions.

* ``held_out``      the real baskets of a split, unchanged;
* ``dose_response`` an anchor with a growing same-sector share of an equal-risk basket,
                    replacements matched on tenor so that only sector changes;
* ``netting``       an all-same-sector basket with a growing share of opposite-side lines;
* ``twin_swap``     real baskets with every twin bond replaced by its twin: observed inputs
                    are identical, only the latent cluster changes;
* ``regime_swap``   real baskets re-dated to a calm and to a stress day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabin.plant.cost import dv01
from cabin.plant.world import World

LINE_COLUMNS = ("day", "basket", "bond_id", "side", "notional", "dv01")
PROBE_COLUMNS = ("probe", "unit", "condition", "level", "anchor")
_RISK_PER_LINE = 1_000.0  # DV01 of every line in a synthetic basket, so shares are counts


def as_singletons(lines: pd.DataFrame) -> pd.DataFrame:
    """The same lines, each traded alone."""
    return lines.assign(basket=-1)


def held_out(world: World, split: str = "test") -> pd.DataFrame:
    t = world.trades
    lines = t[(t["split"] == split) & (t["basket"] >= 0)]
    meta = {
        "probe": "held_out",
        "unit": lines["trade_id"].to_numpy(),
        "condition": "observed",
        "level": 0.0,
        "anchor": True,
    }
    return _with_truth(world, lines.loc[:, list(LINE_COLUMNS)].assign(**meta))


def dose_response(
    world: World, n_anchors: int = 100, size: int = 20, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    bonds = world.bonds
    sector = bonds["sector"].to_numpy()
    log_tenor = np.log(bonds["tenor"].to_numpy())
    day = _pick_day(world, "test", stress=0, rng=rng)
    out = _Frames("dose_response")
    for unit, anchor in enumerate(rng.permutation(len(bonds))[:n_anchors]):
        same = np.flatnonzero((sector == sector[anchor]) & (bonds["bond_id"].to_numpy() != anchor))
        if same.size < size:
            continue
        fillers = rng.choice(np.flatnonzero(sector != sector[anchor]), size=size, replace=False)
        replacements = _nearest_without_reuse(log_tenor[fillers], same, log_tenor[same])
        for k in range(size + 1):
            members = np.r_[anchor, replacements[:k], fillers[k:]]
            out.add(world, members, np.ones(size + 1, dtype=np.int8), day, unit, k / size)
    return out.frame(world)


def netting(world: World, n_anchors: int = 100, size: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sector = world.bonds["sector"].to_numpy()
    day = _pick_day(world, "test", stress=0, rng=rng)
    out = _Frames("netting")
    for unit, anchor in enumerate(rng.permutation(len(sector))[:n_anchors]):
        same = np.flatnonzero(sector == sector[anchor])
        same = same[same != anchor]
        if same.size < size:
            continue
        members = np.r_[anchor, rng.choice(same, size=size, replace=False)]
        for k in range(size + 1):
            side = np.ones(size + 1, dtype=np.int8)
            side[1 : k + 1] = -1
            out.add(world, members, side, day, unit, k / size)
    return out.frame(world)


def twin_swap(world: World, split: str = "test") -> pd.DataFrame:
    twin = world.bonds["true_twin"].to_numpy()
    t = world.trades
    lines = t[(t["split"] == split) & (t["basket"] >= 0)]
    has_twin = lines.groupby("basket")["bond_id"].transform(lambda b: (twin[b] >= 0).any())
    lines = lines[has_twin.to_numpy()]
    original = lines.loc[:, list(LINE_COLUMNS)].assign(condition="original")
    swapped = original.assign(
        bond_id=np.where(twin[lines["bond_id"]] >= 0, twin[lines["bond_id"]], lines["bond_id"]),
        basket=lines["basket"].to_numpy() + t["basket"].max() + 1,
        condition="swapped",
    )
    unit = lines["trade_id"].to_numpy()
    frame = pd.concat([original.assign(unit=unit), swapped.assign(unit=unit)], ignore_index=True)
    return _with_truth(world, frame.assign(probe="twin_swap", level=0.0, anchor=True))


def regime_swap(world: World, split: str = "test", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = world.trades
    lines = t[(t["split"] == split) & (t["basket"] >= 0)]
    baskets = lines["basket"].unique()
    frames = []
    for stress, condition in ((0, "calm"), (1, "stress")):
        days = world.days(split)
        days = days[world.regime[days] == stress]
        new_day = dict(zip(baskets, rng.choice(days, size=baskets.size), strict=True))
        frames.append(
            lines.loc[:, list(LINE_COLUMNS)].assign(
                day=lines["basket"].map(new_day).to_numpy(),
                basket=lines["basket"].to_numpy() + stress * (t["basket"].max() + 1),
                condition=condition,
                level=float(stress),
                unit=lines["trade_id"].to_numpy(),
            )
        )
    frame = pd.concat(frames, ignore_index=True)
    return _with_truth(world, frame.assign(probe="regime_swap", anchor=True))


def _with_truth(world: World, frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.reset_index(drop=True)
    columns = [*LINE_COLUMNS, *PROBE_COLUMNS]
    return pd.concat([frame.loc[:, columns], world.truth(frame)], axis=1)


def _pick_day(world: World, split: str, stress: int, rng: np.random.Generator) -> int:
    days = world.days(split)
    return int(rng.choice(days[world.regime[days] == stress]))


def _nearest_without_reuse(
    targets: np.ndarray, pool: np.ndarray, pool_values: np.ndarray
) -> np.ndarray:
    free = np.ones(pool.size, dtype=bool)
    picks = np.empty(targets.size, dtype=np.int64)
    for i, target in enumerate(targets):
        distance = np.where(free, np.abs(pool_values - target), np.inf)
        j = int(np.argmin(distance))
        picks[i], free[j] = pool[j], False
    return picks


class _Frames:
    """Accumulates synthetic equal-risk baskets."""

    def __init__(self, probe: str) -> None:
        self.probe = probe
        self.parts: list[pd.DataFrame] = []

    def add(
        self, world: World, members: np.ndarray, side: np.ndarray, day: int, unit: int, level: float
    ) -> None:
        duration = world.bonds["duration"].to_numpy()[members]
        notional = _RISK_PER_LINE / (duration * 1e-4)
        anchor = np.zeros(members.size, dtype=bool)
        anchor[0] = True
        self.parts.append(
            pd.DataFrame(
                {
                    "day": day,
                    "basket": len(self.parts),
                    "bond_id": members,
                    "side": side,
                    "notional": notional,
                    "dv01": dv01(notional, duration),
                    "probe": self.probe,
                    "unit": unit,
                    "condition": self.probe,
                    "level": level,
                    "anchor": anchor,
                }
            )
        )

    def frame(self, world: World) -> pd.DataFrame:
        return _with_truth(world, pd.concat(self.parts, ignore_index=True))
