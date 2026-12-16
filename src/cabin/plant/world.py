"""A PLANT world: generation, ground truth, persistence.

Ground truth lives in columns prefixed ``true_``. Everything else is what a model may
observe; :func:`observed` strips the truth. Each part of the world draws from its own
random stream, so a change to one part of the configuration leaves the others unchanged:
worlds that differ only in cost share every bond, market series, mark, trade and noise draw.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cabin import __version__
from cabin.plant.config import WorldConfig
from cabin.plant.cost import dv01, evaluate
from cabin.plant.flow import make_flow
from cabin.plant.market import make_calendar, make_market, make_marks, make_regime
from cabin.plant.universe import make_universe

TRUTH_PREFIX = "true_"
_STREAMS = ("universe", "latent", "regime", "market", "marks", "flow", "premium", "noise")
_TABLES = ("bonds", "market", "marks", "trades")


def observed(frame: pd.DataFrame) -> pd.DataFrame:
    """The columns a model may see: everything except ground truth."""
    return frame.loc[:, [c for c in frame.columns if not c.startswith(TRUTH_PREFIX)]]


@dataclass
class World:
    config: WorldConfig
    seed: int
    bonds: pd.DataFrame
    market: pd.DataFrame
    marks: pd.DataFrame
    trades: pd.DataFrame
    premium: np.ndarray  # latent per-cluster level shift, bps
    market_roles: tuple[str, ...]  # hidden role of each mkt_* column

    @property
    def regime(self) -> np.ndarray:
        return self.market["true_regime"].to_numpy()

    def days(self, *splits: str) -> np.ndarray:
        return self.market.loc[self.market["split"].isin(splits), "day"].to_numpy()

    def truth(self, lines: pd.DataFrame) -> pd.DataFrame:
        """Noise-free cost components for arbitrary lines, e.g. a counterfactual basket."""
        return evaluate(lines, self.bonds, self.regime, self.premium, self.config.cost)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for name in _TABLES:
            getattr(self, name).to_parquet(path / f"{name}.parquet", index=False)
        meta = {
            "cabin_version": __version__,
            "seed": self.seed,
            "config": self.config.to_dict(),
            "premium": self.premium.tolist(),
            "market_roles": list(self.market_roles),
        }
        (path / "world.json").write_text(json.dumps(meta, indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> World:
        path = Path(path)
        meta = json.loads((path / "world.json").read_text())
        tables = {name: pd.read_parquet(path / f"{name}.parquet") for name in _TABLES}
        return cls(
            config=WorldConfig.from_dict(meta["config"]),
            seed=meta["seed"],
            premium=np.asarray(meta["premium"]),
            market_roles=tuple(meta["market_roles"]),
            **tables,
        )


def generate(cfg: WorldConfig, seed: int) -> World:
    """Simulate a world. Deterministic in ``(cfg, seed)``."""
    seeds = np.random.SeedSequence(seed).spawn(len(_STREAMS))
    rng = {name: np.random.default_rng(s) for name, s in zip(_STREAMS, seeds, strict=True)}

    bonds = make_universe(cfg.universe, rng["universe"], rng["latent"])
    calendar = make_calendar(cfg.market, cfg.split)
    regime = make_regime(calendar, cfg.market, rng["regime"])
    market, roles = make_market(calendar, regime, cfg.market, rng["market"])
    marks = make_marks(bonds, len(calendar), cfg.market, rng["marks"])

    lines = make_flow(bonds, calendar, cfg.flow, rng["flow"])
    lines["dv01"] = dv01(
        lines["notional"].to_numpy(), bonds["duration"].to_numpy()[lines["bond_id"]]
    )
    lines.insert(1, "split", calendar["split"].to_numpy()[lines["day"]])
    lines.insert(0, "trade_id", np.arange(len(lines)))

    premium = cfg.cost.cluster_premium_sd * rng["premium"].standard_normal(cfg.universe.n_clusters)
    truth = evaluate(lines, bonds, regime, premium, cfg.cost)
    noise = cfg.cost.noise_bps * rng["noise"].standard_normal(len(lines))

    observed_cols = ["trade_id", "day", "split", "basket", "bond_id", "side", "notional", "dv01"]
    trades = pd.concat([lines[observed_cols], truth], axis=1)
    trades.insert(len(observed_cols), "y", truth["true_mean"].to_numpy() + noise)
    trades["true_noise"] = noise
    trades["true_theme"] = lines["true_theme"].to_numpy()
    return World(cfg, seed, bonds, market, marks, trades, premium, roles)
