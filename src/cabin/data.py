"""What a model sees: the observed world and fixed feature transforms.

Models are fitted on an :class:`ObservedWorld`, which holds no ground-truth columns, so they
cannot read the latent cluster, the regime or the planted effects even by accident. Every
transform is fitted on the training period only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cabin.plant.world import World, observed

TRAINING_PERIOD = ("history", "train")


@dataclass(frozen=True)
class ObservedWorld:
    bonds: pd.DataFrame
    market: pd.DataFrame
    marks: pd.DataFrame
    trades: pd.DataFrame

    @classmethod
    def from_world(cls, world: World) -> ObservedWorld:
        return cls(
            bonds=observed(world.bonds),
            market=observed(world.market),
            marks=observed(world.marks),
            trades=observed(world.trades),
        )

    def lines(self, *splits: str) -> pd.DataFrame:
        return self.trades[self.trades["split"].isin(splits)]


class Featurizer:
    """Bond, line and market features; the target scale.

    * bonds: one-hot sector, maturity bucket and rating; z-scored log tenor, duration and
      log outstanding;
    * lines: side, z-scored log notional and log DV01 (training-line statistics);
    * market: every ``mkt_*`` series, z-scored over the training period;
    * target: mean and standard deviation of ``y`` on training lines.
    """

    def __init__(self, obs: ObservedWorld) -> None:
        b = obs.bonds
        continuous = np.c_[np.log(b["tenor"]), b["duration"], np.log(b["outstanding"])]
        self.bond = np.c_[
            _one_hot(b["sector"]),
            _one_hot(b["bucket"]),
            _one_hot(b["rating"]),
            _zscore(continuous, continuous),
        ].astype(np.float32)

        columns = [c for c in obs.market.columns if c.startswith("mkt_")]
        series = obs.market[columns].to_numpy()
        period = obs.market["split"].isin(TRAINING_PERIOD).to_numpy()
        self.market = _zscore(series, series[period]).astype(np.float32)

        train = obs.lines("train")
        self._size_ref = _size(train)
        self.y_mean = float(train["y"].mean())
        self.y_std = float(train["y"].std())

    @property
    def n_line(self) -> int:
        return 3

    def line(self, lines: pd.DataFrame) -> np.ndarray:
        return np.c_[lines["side"], _zscore(_size(lines), self._size_ref)].astype(np.float32)

    def tabular(self, lines: pd.DataFrame) -> np.ndarray:
        """Bond, line and market features side by side, for the tabular baselines."""
        return np.c_[
            self.bond[lines["bond_id"].to_numpy()],
            self.line(lines),
            self.market[lines["day"].to_numpy()],
        ]


def _size(lines: pd.DataFrame) -> np.ndarray:
    return np.c_[np.log(lines["notional"]), np.log(lines["dv01"])]


def _one_hot(codes: pd.Series) -> np.ndarray:
    values = codes.to_numpy()
    return np.eye(values.max() + 1)[values]


def _zscore(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    sd = reference.std(axis=0)
    return (x - reference.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
