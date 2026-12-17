"""Run models on worlds and collect results.

A run is one (world, world seed, model, model seed). It writes ``metrics.json``,
``probes.parquet`` and, for neural models, ``history.csv`` to
``<out>/<world>/s<seed>/<model>/``. Grids skip runs that already finished, so they resume.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cabin import __version__
from cabin.data import ObservedWorld
from cabin.evaluate import concept_recovery, evaluate
from cabin.graph import build_graph
from cabin.models import make_model
from cabin.models.jepa import JepaConfig, learn_embedding, principal_components
from cabin.plant import generate, get_world, small, with_overrides

# (label, path into metrics.json) for the summary table
SUMMARY = (
    ("rmse_basket", "prediction.rmse_basket"),
    ("effect_r", "effect.corr"),
    ("within_r", "effect.within"),
    ("slope", "effect.slope"),
    ("abs_effect", "effect.mean_abs_est"),
    ("twin_r", "twin.corr"),
    ("twin_sens", "twin.sensitivity"),
    ("amplification", "regime.est_amplification"),
    ("dose_r", "dose.corr"),
    ("netting_r", "netting.corr"),
)


def run_dir(out: Path, world: str, seed: int, model: str, model_seed: int = 0) -> Path:
    suffix = "" if model_seed == 0 else f"_m{model_seed}"
    return Path(out) / world / f"s{seed}" / f"{model}{suffix}"


def run(
    world_name: str,
    seed: int,
    model_name: str,
    out: Path,
    *,
    model_seed: int = 0,
    smoke: bool = False,
    overrides: Iterable[str] = (),
    device: str | None = None,
) -> dict[str, Any]:
    overrides = list(overrides)
    cfg = get_world(world_name)
    cfg = with_overrides(small(cfg) if smoke else cfg, overrides)
    world = generate(cfg, seed)
    model = make_model(model_name, world, seed=model_seed, device=device)
    start = time.perf_counter()
    model.fit(ObservedWorld.from_world(world))
    fit_seconds = time.perf_counter() - start
    metrics, table = evaluate(model, world)

    path = run_dir(out, world_name, seed, model_name, model_seed)
    path.mkdir(parents=True, exist_ok=True)
    record = {
        "world": world_name,
        "seed": seed,
        "model": model_name,
        "model_seed": model_seed,
        "smoke": smoke,
        "overrides": overrides,
        "true_amplification": cfg.cost.stress_amplification,
        "fit_seconds": fit_seconds,
        "model_info": model.describe(),
        "cabin_version": __version__,
        **metrics,
    }
    (path / "metrics.json").write_text(json.dumps(record, indent=2, default=_json))
    table.to_parquet(path / "probes.parquet", index=False)
    history = getattr(model, "history", None)
    if history:
        pd.DataFrame(history).to_csv(path / "history.csv", index=False)
    return record


def grid(
    worlds: Iterable[str],
    seeds: Iterable[int],
    models: Iterable[str],
    out: Path,
    *,
    model_seeds: Iterable[int] = (0,),
    **kwargs: Any,
) -> None:
    for world in worlds:
        for seed in seeds:
            for model in models:
                for model_seed in model_seeds:
                    if (run_dir(out, world, seed, model, model_seed) / "metrics.json").exists():
                        continue
                    record = run(world, seed, model, out, model_seed=model_seed, **kwargs)
                    print(
                        f"{world} s{seed} {model} m{model_seed}: "
                        f"within {record['effect']['within']:.3f} "
                        f"rmse {record['prediction']['rmse_basket']:.3f} "
                        f"({record['fit_seconds']:.0f}s)",
                        flush=True,
                    )


def embeddings(
    world_name: str,
    seed: int,
    out: Path,
    *,
    smoke: bool = False,
    overrides: Iterable[str] = (),
    device: str | None = None,
) -> dict[str, dict[str, float]]:
    """Latent-cluster recovery of each bond encoding (hypothesis H3c); writes
    ``<out>/<world>/s<seed>/embeddings.json``."""
    import torch

    overrides = list(overrides)
    cfg = get_world(world_name)
    world = generate(with_overrides(small(cfg) if smoke else cfg, overrides), seed)
    obs = ObservedWorld.from_world(world)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    steps = 200 if smoke else JepaConfig.steps
    encodings = {
        "jepa": learn_embedding(obs, JepaConfig(device=device, steps=steps)),
        "jepa_baskets": learn_embedding(
            obs, JepaConfig(evidence=("baskets",), device=device, steps=steps)
        ),
        "jepa_days": learn_embedding(
            obs, JepaConfig(evidence=("days",), device=device, steps=steps)
        ),
        "spectral": build_graph(obs).encoding,
        "principal_components": principal_components(obs),
    }
    cluster = world.bonds["true_cluster"].to_numpy()
    record = {name: concept_recovery(z, cluster) for name, z in encodings.items()}
    path = Path(out) / world_name / f"s{seed}"
    path.mkdir(parents=True, exist_ok=True)
    payload = {"world": world_name, "seed": seed, "overrides": overrides, "encodings": record}
    (path / "embeddings.json").write_text(json.dumps(payload, indent=2))
    return record


def collect(out: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(out).glob("*/s*/*/metrics.json")):
        record = json.loads(path.read_text())
        row = {k: record[k] for k in ("world", "seed", "model", "model_seed", "fit_seconds")}
        for label, key in SUMMARY:
            row[label] = _get(record, key)
        row["true_amplification"] = record.get("true_amplification")
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(out: Path, models: Iterable[str] | None = None) -> str:
    """Mean (and sd across world seeds, when there are several) per world and model."""
    runs = collect(out)
    if runs.empty:
        return "no finished runs\n"
    order = list(models) if models else list(dict.fromkeys(runs["model"]))
    labels = [label for label, _ in SUMMARY]
    per_seed = runs.groupby(["world", "model", "seed"])[labels].mean().reset_index()
    lines = []
    for world, block in per_seed.groupby("world"):
        n_seeds = block["seed"].nunique()
        lines += [f"## {world} ({n_seeds} seed{'s' if n_seeds > 1 else ''})", ""]
        lines += ["| model | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
        for model in [m for m in order if m in set(block["model"])]:
            m = block[block["model"] == model]
            cells = [_cell(m[label]) for label in labels]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def _cell(values: pd.Series) -> str:
    v = values.dropna()
    if v.empty:
        return "-"
    return f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f} +/- {v.std():.3f}"


def _get(record: dict[str, Any], key: str) -> Any:
    for part in key.split("."):
        record = record.get(part, {}) if isinstance(record, dict) else {}
    return record if not isinstance(record, dict) else None


def _json(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serialisable: {type(value)}")
