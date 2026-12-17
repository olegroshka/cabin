"""Training and prediction for the neural models.

Batches hold whole baskets (a basket is never split across batches) plus single lines, so
every line always sees its full basket. Model selection uses validation RMSE on observed
costs only; no ground truth is involved.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from cabin.data import Featurizer, ObservedWorld
from cabin.graph import Graph, build_graph
from cabin.models.cabin import CABIN, NetConfig
from cabin.models.jepa import JepaConfig, learn_embedding
from cabin.models.layers import Batch
from cabin.plant.effects import basket_index


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 300
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_lines: int = 1024
    patience: int = 60
    seed: int = 0
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")


class Lines:
    """A frame of lines encoded once as tensors, served in basket-preserving batches."""

    def __init__(self, features: Featurizer, lines: pd.DataFrame, device: str) -> None:
        self.n = len(lines)
        basket = lines["basket"].to_numpy()
        size = pd.Series(basket).map(pd.Series(basket).value_counts()).to_numpy()
        self.basket = basket
        t = {"device": device}
        self.bond = torch.tensor(lines["bond_id"].to_numpy(), dtype=torch.long, **t)
        self.line = torch.tensor(features.line(lines), **t)
        self.day = torch.tensor(lines["day"].to_numpy(), dtype=torch.long, **t)
        self.side = torch.tensor(lines["side"].to_numpy(), dtype=torch.float32, **t)
        self.weight = torch.tensor(lines["dv01"].to_numpy() / 1e3, dtype=torch.float32, **t)
        in_basket = (basket >= 0) & (size >= 2)
        self.in_basket = torch.tensor(in_basket, dtype=torch.float32, **t)
        self.y = None
        if "y" in lines:
            y = (lines["y"].to_numpy() - features.y_mean) / features.y_std
            self.y = torch.tensor(y, dtype=torch.float32, **t)
        self.device = device
        # units: one per basket, one per single line
        unit = np.where(basket >= 0, basket, -1 - np.arange(self.n))
        self._order = np.argsort(unit, kind="stable")
        sorted_unit = unit[self._order]
        self._starts = np.flatnonzero(np.r_[True, sorted_unit[1:] != sorted_unit[:-1]])
        self._sizes = np.diff(np.r_[self._starts, self.n])

    def batches(
        self, batch_lines: int, rng: np.random.Generator | None = None
    ) -> Iterator[tuple[Batch, np.ndarray]]:
        """Yield ``(batch, positions)``; ``positions`` maps batch rows back to frame rows."""
        units = np.arange(self._starts.size)
        if rng is not None:
            units = rng.permutation(units)
        cut = np.flatnonzero(np.diff(np.cumsum(self._sizes[units]) // batch_lines)) + 1
        for chunk in np.split(units, cut):
            yield self._batch(self._positions(chunk))

    def _positions(self, units: np.ndarray) -> np.ndarray:
        starts, sizes = self._starts[units], self._sizes[units]
        offsets = np.repeat(starts - np.r_[0, np.cumsum(sizes)[:-1]], sizes)
        return self._order[np.arange(sizes.sum()) + offsets]

    def _batch(self, positions: np.ndarray) -> tuple[Batch, np.ndarray]:
        p = torch.as_tensor(positions, dtype=torch.long, device=self.device)
        index = torch.as_tensor(basket_index(self.basket[positions]), device=self.device)
        return Batch(
            bond=self.bond[p],
            line=self.line[p],
            day=self.day[p],
            side=self.side[p],
            weight=self.weight[p],
            in_basket=self.in_basket[p],
            index=index,
            y=None if self.y is None else self.y[p],
        ), positions


class NetPredictor:
    """A neural model behind the common ``fit`` / ``predict`` interface."""

    def __init__(self, name: str, cfg: NetConfig, train: TrainConfig | None = None) -> None:
        self.name = name
        self.cfg = cfg
        self.train_cfg = train or TrainConfig()
        self.history: list[dict[str, float]] = []

    def build(self, obs: ObservedWorld) -> NetPredictor:
        """Features, relations and an untrained network, seeded."""
        torch.manual_seed(self.train_cfg.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.features = f = Featurizer(obs)
        self.model = CABIN(
            self.cfg, torch.tensor(f.bond), torch.tensor(f.market), f.n_line, self._relation(obs)
        ).to(self.train_cfg.device)
        return self

    def _relation(self, obs: ObservedWorld) -> torch.Tensor | Graph | None:
        cfg = self.cfg
        if cfg.relations == "jepa":
            jepa = JepaConfig(
                evidence=cfg.evidence,
                dim=cfg.embedding_dim,
                steps=cfg.embedding_steps,
                seed=self.train_cfg.seed,
                device=self.train_cfg.device,
            )
            embedding = learn_embedding(obs, jepa)
            torch.manual_seed(self.train_cfg.seed)  # the network's initialisation stays put
            return torch.tensor(embedding)
        if cfg.relations == "graph":
            return build_graph(obs, cfg.views, cfg.neighbours, cfg.spectral_dim)
        return None

    def fit(self, obs: ObservedWorld) -> NetPredictor:
        tc = self.train_cfg
        self.build(obs)
        f = self.features
        rng = np.random.default_rng(tc.seed)
        train = Lines(f, obs.lines("train"), tc.device)
        val = obs.lines("val")

        opt = torch.optim.AdamW(self.model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc.epochs)
        best, best_state, stale = np.inf, None, 0
        for epoch in range(tc.epochs):
            start = time.perf_counter()
            self.model.train()
            total = 0.0
            for batch, _ in train.batches(tc.batch_lines, rng):
                loss = torch.nn.functional.mse_loss(self.model(batch), batch.y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total += loss.item() * batch.bond.shape[0]
            schedule.step()
            val_rmse = float(np.sqrt(np.mean((self.predict(val) - val["y"].to_numpy()) ** 2)))
            train_rmse = float(np.sqrt(total / train.n)) * f.y_std
            self.history.append(
                {
                    "epoch": epoch,
                    "train_rmse": train_rmse,
                    "val_rmse": val_rmse,
                    "seconds": time.perf_counter() - start,
                }
            )
            if val_rmse < best - 1e-4:
                best, best_state, stale = val_rmse, copy.deepcopy(self.model.state_dict()), 0
            else:
                stale += 1
                if stale >= tc.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, lines: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        encoded = Lines(self.features, lines, self.train_cfg.device)
        out = np.empty(encoded.n, dtype=np.float64)
        for batch, positions in encoded.batches(8192):
            out[positions] = self.model(batch).double().cpu().numpy()
        return out * self.features.y_std + self.features.y_mean

    def describe(self) -> dict[str, object]:
        return {"epochs": len(self.history), "view_weights": self.model.view_weights()}
