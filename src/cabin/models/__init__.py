"""The model ladder.

Every model implements ``fit(observed_world)`` and ``predict(lines) -> costs (bps)``. The
oracle is the planted cost function itself: the ceiling every other model is measured
against. It is the only model that reads ground truth.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Protocol

import numpy as np
import pandas as pd

from cabin.data import ObservedWorld
from cabin.plant.world import World

NET_MODELS: dict[str, dict[str, object]] = {
    "mlp": {"basket": "none"},
    "deepsets": {"basket": "pool"},
    "settransformer": {"basket": "attention"},
    "cabin_i": {"basket": "interaction"},
    "cabin_ij": {"basket": "interaction", "relations": "jepa"},
    "cabin": {"basket": "interaction", "relations": "jepa", "context": "film"},
    # relations by message passing instead of a JEPA embedding
    "cabin_ig": {"basket": "interaction", "relations": "graph"},
    # JEPA embeddings learned from one kind of evidence only
    "cabin_ij_baskets": {"basket": "interaction", "relations": "jepa", "evidence": ("baskets",)},
    "cabin_ij_days": {"basket": "interaction", "relations": "jepa", "evidence": ("days",)},
}
TABULAR_MODELS: dict[str, tuple[str, bool]] = {
    "ridge": ("ridge", False),
    "ridge_hand": ("ridge", True),
    "gbm_hand": ("gbm", True),
}
MODELS = ("oracle", *TABULAR_MODELS, *NET_MODELS)


class Predictor(Protocol):
    name: str

    def fit(self, obs: ObservedWorld) -> Predictor: ...

    def predict(self, lines: pd.DataFrame) -> np.ndarray: ...

    def describe(self) -> dict[str, object]: ...


class Oracle:
    """The planted cost function (noise-free)."""

    name = "oracle"

    def __init__(self, world: World) -> None:
        self.world = world

    def fit(self, obs: ObservedWorld) -> Oracle:
        return self

    def predict(self, lines: pd.DataFrame) -> np.ndarray:
        return self.world.truth(lines)["true_mean"].to_numpy()

    def describe(self) -> dict[str, object]:
        return {}


def make_model(name: str, world: World, seed: int = 0, device: str | None = None) -> Predictor:
    if name == "oracle":
        return Oracle(world)
    if name in TABULAR_MODELS:
        from cabin.models.tabular import TabularPredictor

        kind, basket = TABULAR_MODELS[name]
        return TabularPredictor(name, kind, basket, seed)
    if name in NET_MODELS:
        from cabin.models.cabin import NetConfig
        from cabin.models.fit import NetPredictor, TrainConfig

        train = TrainConfig(seed=seed)
        if device is not None:
            train = replace(train, device=device)
        return NetPredictor(name, NetConfig(**NET_MODELS[name]), train)  # type: ignore[arg-type]
    raise KeyError(f"unknown model {name!r}; choose from {MODELS}")
