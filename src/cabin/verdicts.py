"""Verdicts on the pre-registered hypotheses in HYPOTHESES.md.

A condition passes if it holds for the mean over the world seeds and for at least four of
the five seeds individually; a hypothesis passes if all its conditions do. The runs are read
from the layout the confirmatory study writes, for a name such as ``main``:

    <runs>/<name>                    cabin grid: every world and model
    <runs>/<name>_cotrade_only       W3 grid with market.comove_beta=0
    <runs>/<name>_comove_only        W3 grid with flow.theme_cluster=0
    <runs>/<name>_emb, <runs>/<name>_emb_cotrade_only, <runs>/<name>_emb_comove_only
                                     cabin embeddings W3, for the same three settings
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cabin.experiment import run_dir

SEEDS = (1, 2, 3, 4, 5)
REQUIRED = 4  # seeds that must pass individually
SETTINGS = {"default": "", "cotrade_only": "_cotrade_only", "comove_only": "_comove_only"}
WITHIN = "effect.within"

# H6 compares CABIN with every other non-oracle model (ridge estimates no effect).
W5_RIVALS = (
    "ridge_hand",
    "gbm_hand",
    "mlp",
    "deepsets",
    "settransformer",
    "cabin_i",
    "cabin_ij",
    "cabin_ig",
)


class _Reader:
    """Metric values per seed, or their mean over seeds."""

    def __init__(self, runs: Path, name: str, seeds: tuple[int, ...], pooled: bool):
        self.runs, self.name, self.seeds, self.pooled = Path(runs), name, seeds, pooled

    def __call__(self, world: str, model: str, key: str = WITHIN, setting: str = "default"):
        out = self.runs / f"{self.name}{SETTINGS[setting]}"
        values = []
        for seed in self.seeds:
            node = json.loads((run_dir(out, world, seed, model) / "metrics.json").read_text())
            for part in key.split("."):
                node = node[part]
            values.append(float(node))
        return self._reduce(values)

    def purity(self, encoding: str, setting: str = "default"):
        out = self.runs / f"{self.name}_emb{SETTINGS[setting]}"
        values = [
            json.loads((out / "W3" / f"s{seed}" / "embeddings.json").read_text())["encodings"][
                encoding
            ]["purity"]
            for seed in self.seeds
        ]
        return self._reduce(values)

    def _reduce(self, values: list[float]):
        array = np.asarray(values, dtype=float)
        return float(array.mean()) if self.pooled else array


Margin = Callable[[_Reader], "float | np.ndarray"]


@dataclass(frozen=True)
class Condition:
    hypothesis: str
    text: str
    margin: Margin  # >= 0 (or > 0 when strict) where the condition holds
    strict: bool = False


def _band(a, lo: float, hi: float):
    return np.minimum(a - lo, hi - a)


def _best(m: _Reader, models, key: str, best=np.maximum, **kw):
    values = [m("W5", model, key, **kw) for model in models]
    out = values[0]
    for v in values[1:]:
        out = best(out, v)
    return out


CONDITIONS = (
    Condition("H1", "W1: cabin_i within >= 0.80", lambda m: m("W1", "cabin_i") - 0.80),
    Condition(
        "H1",
        "W1: cabin_i - deepsets within >= 0.10",
        lambda m: m("W1", "cabin_i") - m("W1", "deepsets") - 0.10,
    ),
    Condition("H1", "W2: cabin_i within >= 0.80", lambda m: m("W2", "cabin_i") - 0.80),
    Condition(
        "H1",
        "W2: cabin_i - deepsets within >= 0.10",
        lambda m: m("W2", "cabin_i") - m("W2", "deepsets") - 0.10,
    ),
    Condition(
        "H2",
        "W2: cabin_i within >= gbm_hand within - 0.02",
        lambda m: m("W2", "cabin_i") - m("W2", "gbm_hand") + 0.02,
    ),
    Condition("H2", "W2: cabin_i dose r >= 0.90", lambda m: m("W2", "cabin_i", "dose.corr") - 0.90),
    Condition(
        "H2", "W2: cabin_i netting r >= 0.90", lambda m: m("W2", "cabin_i", "netting.corr") - 0.90
    ),
    Condition(
        "H3", "W3: cabin_ij twin r >= 0.50", lambda m: m("W3", "cabin_ij", "twin.corr") - 0.50
    ),
    Condition(
        "H3",
        "W3: cabin_ij - cabin_i within >= 0.05",
        lambda m: m("W3", "cabin_ij") - m("W3", "cabin_i") - 0.05,
    ),
    Condition(
        "H3",
        "W1: |cabin_ij - cabin_i| within <= 0.03",
        lambda m: 0.03 - np.abs(m("W1", "cabin_ij") - m("W1", "cabin_i")),
    ),
    Condition(
        "H3",
        "W2: |cabin_ij - cabin_i| within <= 0.03",
        lambda m: 0.03 - np.abs(m("W2", "cabin_ij") - m("W2", "cabin_i")),
    ),
    *(
        Condition(
            "H3b",
            f"W3 {setting}: cabin_ij within >= best single-evidence within - 0.03",
            lambda m, s=setting: (
                m("W3", "cabin_ij", setting=s)
                - np.maximum(
                    m("W3", "cabin_ij_baskets", setting=s), m("W3", "cabin_ij_days", setting=s)
                )
                + 0.03
            ),
        )
        for setting in ("cotrade_only", "comove_only")
    ),
    Condition(
        "H3c",
        "W3: JEPA purity >= max(spectral, principal components) + 0.05",
        lambda m: (
            m.purity("jepa")
            - np.maximum(m.purity("spectral"), m.purity("principal_components"))
            - 0.05
        ),
    ),
    Condition(
        "H4",
        "W4: cabin amplification in [1.8, 2.2]",
        lambda m: _band(m("W4", "cabin", "regime.est_amplification"), 1.8, 2.2),
    ),
    Condition(
        "H4",
        "W4: cabin amplification closer to 2.0 than cabin_ij",
        lambda m: (
            np.abs(m("W4", "cabin_ij", "regime.est_amplification") - 2.0)
            - np.abs(m("W4", "cabin", "regime.est_amplification") - 2.0)
        ),
        strict=True,
    ),
    Condition(
        "H5",
        "W0: cabin mean |effect| <= 0.5 bps",
        lambda m: 0.5 - m("W0", "cabin", "effect.mean_abs_est"),
    ),
    Condition(
        "H6",
        "W5: cabin within beats every other model",
        lambda m: m("W5", "cabin") - _best(m, W5_RIVALS, WITHIN),
        strict=True,
    ),
    Condition(
        "H6",
        "W5: cabin basket RMSE beats every other model",
        lambda m: (
            _best(m, ("ridge", *W5_RIVALS), "prediction.rmse_basket", best=np.minimum)
            - m("W5", "cabin", "prediction.rmse_basket")
        ),
        strict=True,
    ),
)


@dataclass(frozen=True)
class Verdict:
    condition: Condition
    per_seed: np.ndarray  # margin for each seed
    pooled: float  # margin of the seed means
    passed: bool

    @property
    def seeds_passing(self) -> int:
        return int(np.sum(_holds(self.per_seed, self.condition.strict)))


def _holds(margin, strict: bool):
    return margin > 0 if strict else margin >= 0


def verdicts(runs: Path, name: str = "main", seeds: tuple[int, ...] = SEEDS) -> list[Verdict]:
    per_seed, pooled = _Reader(runs, name, seeds, False), _Reader(runs, name, seeds, True)
    out = []
    for c in CONDITIONS:
        margins = np.asarray(c.margin(per_seed), dtype=float)
        mean = float(c.margin(pooled))
        passed = bool(_holds(mean, c.strict)) and int(np.sum(_holds(margins, c.strict))) >= min(
            REQUIRED, len(seeds)
        )
        out.append(Verdict(c, margins, mean, passed))
    return out


def to_markdown(results: list[Verdict]) -> str:
    """Conditions with their margins (positive where the condition holds), then hypotheses."""
    lines = [
        "| hypothesis | condition | margin of means | margin per seed | seeds | verdict |",
        "|---|---|---|---|---|---|",
    ]
    for v in results:
        seeds = " ".join(f"{x:+.3f}" for x in v.per_seed)
        lines.append(
            f"| {v.condition.hypothesis} | {v.condition.text} | {v.pooled:+.3f} | {seeds} "
            f"| {v.seeds_passing}/{len(v.per_seed)} | {'pass' if v.passed else 'fail'} |"
        )
    lines += ["", "| hypothesis | verdict |", "|---|---|"]
    for h in dict.fromkeys(v.condition.hypothesis for v in results):
        ok = all(v.passed for v in results if v.condition.hypothesis == h)
        lines.append(f"| {h} | {'pass' if ok else 'fail'} |")
    return "\n".join(lines) + "\n"
