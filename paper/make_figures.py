"""Figures, tables and quoted numbers for the paper, from the study's outputs.

    uv sync --extra cu128 --group paper
    uv run python paper/make_figures.py --runs runs

Writes vector figures to ``paper/figures/``, LaTeX tables to ``paper/tables/`` and every
number the text quotes to ``paper/numbers.tex``, so the paper cannot drift from the runs.
Statistics are means over the five world seeds of the study. The two panels that show
individual bonds (the embedding maps) recompute the encodings of world seed 1, which is
deterministic, and check them against the stored scores.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cabin.data import Featurizer, ObservedWorld
from cabin.evaluate import concept_recovery
from cabin.experiment import collect, run_dir
from cabin.graph import build_graph
from cabin.models.jepa import JepaConfig, learn_embedding, principal_components
from cabin.plant import generate, get_world
from cabin.plant.card import card
from cabin.plant.metrics import effect_metrics

HERE = Path(__file__).parent
SEEDS = (1, 2, 3, 4, 5)
SHOW_SEED = 1  # world seed of the panels that show individual lines or bonds
WORLDS = ("W0", "W1", "W2", "W3", "W4", "W5")

# Colour follows the model family; text stays in the text inks.
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
CABIN, HAND, OTHER = "#257de0", "#f47230", "#8c8c8c"
HIGHLIGHT = ("#257de0", "#f47230", "#00b894")  # three clusters on the embedding maps

NAMES = {
    "ridge_hand": "Linear, hand-built",
    "gbm_hand": "Boosted trees, hand-built",
    "mlp": "MLP, no basket",
    "deepsets": "Deep Sets",
    "settransformer": "Set Transformer",
    "cabin_i": "CABIN, no relations",
    "cabin_ig": "CABIN, message passing",
    "cabin_ij": "CABIN, JEPA relations",
    "cabin": "CABIN, JEPA + FiLM",
}
FAMILY = {"ridge_hand": HAND, "gbm_hand": HAND, "mlp": OTHER, "deepsets": OTHER}
FAMILY |= {"settransformer": OTHER}
ENCODINGS = {
    "spectral": "Spectral encoding",
    "principal_components": "Principal components",
    "jepa_baskets": "JEPA, baskets only",
    "jepa_days": "JEPA, prices only",
    "jepa": "JEPA, both",
}
SETTINGS = {
    "": "Both channels",
    "_cotrade_only": "Co-trading only",
    "_comove_only": "Co-movement only",
}

FULL_WIDTH = 6.5  # inches: text width of the paper
NO_RESPONSE = 0.01  # twin sensitivity below which a model does not respond to the swap


def style() -> None:
    plt.rcParams.update(
        {
            "text.usetex": True,
            "text.latex.preamble": r"\usepackage{XCharter}\usepackage[xcharter]{newtxmath}",
            "font.family": "serif",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def save(fig: plt.Figure, path: Path, **kwargs: object) -> None:
    """Save without a creation date, which would change the file on every build."""
    fig.savefig(path, metadata={"CreationDate": None}, **kwargs)
    plt.close(fig)


# ---------------------------------------------------------------- data


def load(runs: Path) -> pd.DataFrame:
    frames = [collect(runs / name).assign(setting=suffix) for suffix, name in _grids()]
    out = pd.concat(frames, ignore_index=True)
    return out[out["seed"].isin(SEEDS) & (out["model_seed"] == 0)]


def _grids():
    return (
        ("", "main"),
        ("_cotrade_only", "main_cotrade_only"),
        ("_comove_only", "main_comove_only"),
    )


def embedding_scores(runs: Path) -> pd.DataFrame:
    rows = []
    for suffix in SETTINGS:
        for seed in SEEDS:
            path = runs / f"main_emb{suffix}" / "W3" / f"s{seed}" / "embeddings.json"
            for name, r in json.loads(path.read_text())["encodings"].items():
                rows.append({"setting": suffix, "seed": seed, "encoding": name, **r})
    return pd.DataFrame(rows)


def probes(runs: Path, world: str, model: str, probe: str) -> pd.DataFrame:
    frame = pd.read_parquet(run_dir(runs / "main", world, SHOW_SEED, model) / "probes.parquet")
    return frame[frame["probe"] == probe]


# ---------------------------------------------------------------- figure helpers


def seed_dots(ax, y: float, values: np.ndarray, colour: str) -> None:
    """Five world seeds as small dots and their mean as a short vertical bar."""
    ax.scatter(values, np.full(len(values), y), s=7, color=colour, alpha=0.45, lw=0, zorder=3)
    ax.plot([values.mean()] * 2, [y - 0.32, y + 0.32], color=colour, lw=1.6, zorder=4)


def rows_axis(ax, labels: list[str], show: bool) -> None:
    ax.set_ylim(len(labels) - 0.4, -0.6)
    ax.set_yticks(range(len(labels)))
    if show:
        ax.set_yticklabels(labels)
    else:
        ax.tick_params(labelleft=False)
    for y in range(len(labels)):
        ax.axhline(y, color=GRID, lw=0.5, zorder=0)
    ax.spines["left"].set_visible(False)


def hexbin(ax, x: np.ndarray, y: np.ndarray, lim: float) -> None:
    ax.hexbin(
        x,
        y,
        gridsize=36,
        extent=(-lim, lim, -lim, lim),
        bins="log",
        mincnt=1,
        cmap="Blues",
        linewidths=0.0,
        vmin=0.6,
    )
    ax.plot([-lim, lim], [-lim, lim], color=INK_2, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")


def corner(ax, text: str) -> None:
    ax.text(0.04, 0.96, text, transform=ax.transAxes, ha="left", va="top", color=INK, fontsize=7)


# ---------------------------------------------------------------- figures


def fig_overview(runs_df: pd.DataFrame, out: Path) -> None:
    """Within-basket recovery by model and world; false effects in the null world."""
    models = list(NAMES)
    labels = [NAMES[m] for m in models]
    main = runs_df[runs_df["setting"] == ""]
    fig, axes = plt.subplots(2, 3, figsize=(FULL_WIDTH, 3.5), sharey=True)
    titles = {
        "W0": "W0: no effect planted",
        "W1": "W1: linear crowding",
        "W2": "W2: thresholds and netting",
        "W3": "W3: + hidden holder cluster",
        "W4": "W4: W2 + stress amplification",
        "W5": "W5: everything",
    }
    for ax, world in zip(axes.flat, WORLDS, strict=True):
        block = main[main["world"] == world]
        metric = "abs_effect" if world == "W0" else "within_r"
        for y, model in enumerate(models):
            values = block.loc[block["model"] == model].sort_values("seed")[metric].to_numpy()
            seed_dots(ax, y, values, FAMILY.get(model, CABIN))
        rows_axis(ax, labels, world in ("W0", "W3"))
        ax.set_title(titles[world], loc="left", pad=3)
        if world == "W0":
            ax.set_xlim(0, 0.6)
            ax.set_xticks([0, 0.2, 0.4, 0.6])
            ax.set_xlabel(r"mean $|$estimated effect$|$ (bps)")
        else:
            ax.set_xlim(0.2, 1.0)
            ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
            ax.set_xlabel(r"within-basket correlation")
    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    save(fig, out / "overview.pdf")


def fig_interaction(runs: Path, out: Path) -> dict[str, float]:
    """Estimated against planted effects, within baskets, in W2."""
    models = ("deepsets", "settransformer", "cabin_i")
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.25), sharey=True)
    lim, rs = 22.0, {}
    for ax, model in zip(axes, models, strict=True):
        p = probes(runs, "W2", model, "held_out")
        codes = pd.factorize(p["basket"])[0]
        true = p["true_effect"] - p.groupby(codes)["true_effect"].transform("mean")
        est = p["est_effect"] - p.groupby(codes)["est_effect"].transform("mean")
        r = effect_metrics(p["true_effect"], p["est_effect"], p["basket"])["within"]
        rs[model] = r
        hexbin(ax, true.to_numpy(), est.to_numpy(), lim)
        ax.set_title(NAMES[model], loc="left", pad=3)
        corner(ax, rf"$r = {r:.2f}$")
    axes[0].set_ylabel("estimated (bps)")
    axes[1].set_xlabel("planted composition effect of a line, net of its basket mean (bps)")
    fig.tight_layout(w_pad=1.2)
    save(fig, out / "interaction.pdf")
    return rs


def bond_encodings(seed: int, device: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    world = generate(get_world("W3"), seed)
    obs = ObservedWorld.from_world(world)
    encodings = {
        "attributes": Featurizer(obs).bond,
        "principal_components": principal_components(obs),
        "spectral": build_graph(obs).encoding,
        "jepa": learn_embedding(obs, JepaConfig(device=device)),
    }
    return encodings, world.bonds["true_cluster"].to_numpy()


def attribute_purity() -> np.ndarray:
    out = []
    for seed in SEEDS:
        world = generate(get_world("W3"), seed)
        z = Featurizer(ObservedWorld.from_world(world)).bond
        out.append(concept_recovery(z, world.bonds["true_cluster"].to_numpy())["purity"])
    return np.asarray(out)


def fig_embeddings(scores: pd.DataFrame, attributes: np.ndarray, device: str, out: Path) -> None:
    """Bonds of W3 laid out by each encoding; three of the eight hidden clusters in colour."""
    from sklearn.manifold import TSNE

    encodings, cluster = bond_encodings(SHOW_SEED, device)
    stored = scores[(scores["setting"] == "") & (scores["seed"] == SHOW_SEED)]
    for name in ("jepa", "spectral", "principal_components"):
        again = concept_recovery(encodings[name], cluster)["purity"]
        kept = stored.loc[stored["encoding"] == name, "purity"].item()
        if abs(again - kept) > 1e-6:
            raise RuntimeError(f"{name}: recomputed purity {again:.4f} differs from {kept:.4f}")
    default = scores[scores["setting"] == ""]
    purity = {
        name: default.loc[default["encoding"] == name, "purity"].mean()
        for name in ("principal_components", "spectral", "jepa")
    }
    purity["attributes"] = attributes.mean()
    titles = {
        "attributes": "Bond attributes",
        "principal_components": "Principal components of returns",
        "spectral": "Spectral encoding of relations",
        "jepa": "JEPA embedding",
    }
    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 1.95))
    shown = np.isin(cluster, range(len(HIGHLIGHT)))
    for ax, name in zip(axes, titles, strict=True):
        xy = TSNE(
            n_components=2, perplexity=30, metric="cosine", init="pca", random_state=0
        ).fit_transform(encodings[name].astype(np.float64))
        ax.scatter(*xy[~shown].T, s=1.5, color="#cfcfcf", lw=0, rasterized=True)
        for c, colour in enumerate(HIGHLIGHT):
            ax.scatter(*xy[cluster == c].T, s=2.5, color=colour, lw=0, rasterized=True)
        ax.set_title(titles[name], loc="left", pad=3, fontsize=7.5)
        corner(ax, f"purity {purity[name]:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    fig.tight_layout(w_pad=0.6)
    save(fig, out / "embeddings.pdf", dpi=400)


def fig_fusion(scores: pd.DataFrame, out: Path) -> None:
    """Cluster purity of each encoding when the cluster shows in both channels or in one."""
    names = list(ENCODINGS)
    chance = scores["chance"].mean()
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 1.75), sharey=True)
    for ax, (suffix, title) in zip(axes, SETTINGS.items(), strict=True):
        block = scores[scores["setting"] == suffix]
        for y, name in enumerate(names):
            values = block.loc[block["encoding"] == name].sort_values("seed")["purity"].to_numpy()
            seed_dots(ax, y, values, CABIN if name.startswith("jepa") else OTHER)
        rows_axis(ax, [ENCODINGS[n] for n in names], ax is axes[0])
        ax.axvline(chance, color=INK_2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left", pad=3)
    axes[0].text(chance + 0.02, 0, "chance", color=INK_2, fontsize=6.5, va="center")
    axes[1].set_xlabel("cluster purity: share of a bond's 10 nearest neighbours in its cluster")
    fig.tight_layout(w_pad=0.8)
    save(fig, out / "fusion.pdf")


def fig_twin(runs: Path, out: Path) -> None:
    """Cost changes when bonds are swapped for twins with identical attributes."""
    models = {
        "cabin_i": "No relations",
        "cabin_ig": "Message passing",
        "cabin_ij": "JEPA relations",
    }
    fig, axes = plt.subplots(1, 3, figsize=(FULL_WIDTH, 2.25), sharey=True)
    lim = 14.0
    for ax, (model, title) in zip(axes, models.items(), strict=True):
        p = probes(runs, "W3", model, "twin_swap")
        a = p[p["condition"] == "original"].set_index("unit").sort_index()
        b = p[p["condition"] == "swapped"].set_index("unit").sort_index()
        true = (b["true_mean"] - a["true_mean"]).to_numpy()
        est = (b["pred"] - a["pred"]).to_numpy()
        hexbin(ax, true, est, lim)
        moved = est.std() > 1e-6
        corner(ax, rf"$r = {np.corrcoef(true, est)[0, 1]:.2f}$" if moved else "no response")
        ax.set_title(title, loc="left", pad=3)
    axes[0].set_ylabel("estimated (bps)")
    axes[1].set_xlabel("planted change in a line's cost when twins replace bonds (bps)")
    fig.tight_layout(w_pad=1.2)
    save(fig, out / "twin.pdf")


def fig_sweeps(runs: Path, out: Path) -> None:
    """Dose-response and netting sweeps in W2 (appendix)."""
    series = {"cabin_i": ("CABIN", CABIN), "gbm_hand": ("Trees, hand-built", HAND)}
    series |= {"deepsets": ("Deep Sets", OTHER)}
    panels = {
        "dose_response": ("share of the rest of the basket in the line's sector", "Crowding"),
        "netting": ("share of the basket on the opposite side", "Netting"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.2))
    for ax, (probe, (xlabel, title)) in zip(axes, panels.items(), strict=True):
        truth = None
        for model, (label, colour) in series.items():
            p = probes(runs, "W2", model, probe).groupby("level")[["true_effect", "est_effect"]]
            curve = p.mean()
            truth = curve["true_effect"]
            ax.plot(curve.index, curve["est_effect"], color=colour, lw=1.4, label=label)
        ax.plot(truth.index, truth.to_numpy(), color=INK, lw=1.0, ls=(0, (3, 2)), label="planted")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, loc="left", pad=3)
        ax.set_xlabel(xlabel)
        ax.axhline(0, color=GRID, lw=0.5, zorder=0)
    axes[0].set_ylabel("composition effect of the line (bps)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=7, handlelength=2.2)
    fig.tight_layout(w_pad=1.5)
    save(fig, out / "sweeps.pdf")


def fig_stress(runs_df: pd.DataFrame, ceilings: np.ndarray, out: Path) -> None:
    """Estimated stress amplification per world seed in W4 (appendix)."""
    models = ["gbm_hand", "cabin_i", "cabin_ig", "cabin_ij", "cabin"]
    block = runs_df[(runs_df["setting"] == "") & (runs_df["world"] == "W4")]
    fig, ax = plt.subplots(figsize=(4.2, 1.7))
    for y, model in enumerate(models):
        values = block.loc[block["model"] == model].sort_values("seed")["amplification"]
        seed_dots(ax, y, values.to_numpy(), FAMILY.get(model, CABIN))
    rows_axis(ax, [NAMES[m] for m in models], True)
    ax.axvspan(ceilings.min(), ceilings.max(), color=GRID, lw=0, zorder=0)
    ax.axvline(2.0, color=INK, lw=0.8, ls=(0, (3, 2)))
    ax.text(2.02, -0.45, "planted", color=INK, fontsize=6.5, va="center")
    ax.set_xlim(1.2, 2.4)
    ax.set_xlabel("stress / calm composition effect")
    fig.tight_layout()
    save(fig, out / "stress.pdf")


# ---------------------------------------------------------------- tables and numbers


def _cell(values: pd.Series, digits: int = 3) -> str:
    """Mean over markets with the standard deviation in small type."""
    v = values.dropna()
    if v.empty:
        return "--"
    mean = f"{v.mean():.{digits}f}".replace("-", "$-$")
    return rf"{mean}\,{{\scriptsize({v.std():.{digits}f})}}"


def table_results(runs_df: pd.DataFrame, out: Path) -> None:
    main = runs_df[runs_df["setting"] == ""]
    models = ["oracle", "ridge", *NAMES, "cabin_ij_baskets", "cabin_ij_days"]
    names = {"oracle": "Planted cost", "ridge": "Linear", **NAMES}
    names |= {
        "cabin_ij_baskets": "CABIN, JEPA from baskets",
        "cabin_ij_days": "CABIN, JEPA from prices",
    }
    blocks = (
        ("within_r", "Within-basket correlation of estimated and planted effects", WORLDS[1:], 3),
        ("rmse_basket", "RMSE on basket lines (bps); the noise floor is 4.0", WORLDS, 2),
    )
    lines = []
    for metric, caption, worlds, digits in blocks:
        lines += [
            r"\midrule",
            rf"\multicolumn{{{len(WORLDS) + 1}}}{{l}}{{\emph{{{caption}}}}}\\",
        ]
        for model in models:
            cells = []
            for world in WORLDS:
                v = main.loc[(main["world"] == world) & (main["model"] == model), metric]
                cells.append(_cell(v, digits) if world in worlds else "")
            if any(c not in ("", "--") for c in cells):
                lines.append(f"{names[model]} & " + " & ".join(cells) + r" \\")
    body = "\n".join(lines)
    (out / "results.tex").write_text(
        r"\begin{tabular}{l"
        + "c" * len(WORLDS)
        + "}\n\\toprule\n& "
        + " & ".join(WORLDS)
        + r" \\"
        + "\n"
        + body
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def table_probes(runs_df: pd.DataFrame, out: Path) -> None:
    main = runs_df[runs_df["setting"] == ""]
    columns = (
        ("W0", "abs_effect", 2),
        ("W2", "dose_r", 3),
        ("W2", "netting_r", 3),
        ("W3", "twin_r", 3),
        ("W5", "twin_r", 3),
        ("W4", "amplification", 2),
        ("W5", "amplification", 2),
    )
    models = ["oracle", *NAMES, "cabin_ij_baskets", "cabin_ij_days"]
    names = {"oracle": "Planted cost", **NAMES}
    names |= {
        "cabin_ij_baskets": "CABIN, JEPA from baskets",
        "cabin_ij_days": "CABIN, JEPA from prices",
    }
    lines = []
    for model in models:
        cells = []
        for world, metric, digits in columns:
            rows = main[(main["world"] == world) & (main["model"] == model)]
            # a model whose estimated changes have under 1% of the planted spread does not respond
            silent = metric == "twin_r" and not (rows["twin_sens"].fillna(0) > NO_RESPONSE).all()
            cells.append("--" if silent else _cell(rows[metric], digits))
        lines.append(f"{names[model]} & " + " & ".join(cells) + r" \\")
    head = (
        r"& $|$effect$|$ & dose $r$ & netting $r$ & twin $r$ & twin $r$ & ratio & ratio \\"
        "\n& W0 & W2 & W2 & W3 & W5 & W4 & W5 \\\\"
    )
    (out / "probes.tex").write_text(
        "\\begin{tabular}{lccccccc}\n\\toprule\n"
        + head
        + "\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def table_embeddings(scores: pd.DataFrame, attributes: np.ndarray, out: Path) -> None:
    lines = []
    for name, label in [("attributes", "Bond attributes"), *ENCODINGS.items()]:
        cells = []
        for suffix in SETTINGS:
            if name == "attributes":
                cells += [_cell(pd.Series(attributes)) if suffix == "" else "", ""]
                continue
            block = scores[(scores["setting"] == suffix) & (scores["encoding"] == name)]
            cells += [_cell(block["purity"]), _cell(block["linear"])]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    head = (
        r"& \multicolumn{2}{c}{Both channels} & \multicolumn{2}{c}{Co-trading only}"
        r" & \multicolumn{2}{c}{Co-movement only} \\"
        "\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
        r"& purity & linear & purity & linear & purity & linear \\"
    )
    (out / "embeddings.tex").write_text(
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        + head
        + "\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def table_settings(runs_df: pd.DataFrame, out: Path) -> None:
    """Cost recovery in W3 when the hidden cluster shows in both channels or in one."""
    models = {
        "cabin_i": "No relations",
        "cabin_ij": "JEPA, both",
        "cabin_ij_baskets": "JEPA, baskets only",
        "cabin_ij_days": "JEPA, prices only",
    }
    block = runs_df[runs_df["world"] == "W3"]
    lines = []
    for model, label in models.items():
        cells = []
        for suffix in SETTINGS:
            b = block[(block["setting"] == suffix) & (block["model"] == model)]
            silent = not (b["twin_sens"].fillna(0) > NO_RESPONSE).all()
            cells += [_cell(b["within_r"]), "--" if silent else _cell(b["twin_r"])]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    head = (
        r"& \multicolumn{2}{c}{Both channels} & \multicolumn{2}{c}{Co-trading only}"
        r" & \multicolumn{2}{c}{Co-movement only} \\"
        "\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
        r"& within $r$ & twin $r$ & within $r$ & twin $r$ & within $r$ & twin $r$ \\"
    )
    (out / "settings.tex").write_text(
        "\\begin{tabular}{lcccccc}\n\\toprule\n"
        + head
        + "\n\\midrule\n"
        + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
    )


def world_cards() -> pd.DataFrame:
    rows = []
    for world in WORLDS:
        for seed in SEEDS:
            c = card(generate(get_world(world), seed))
            rows.append(
                {
                    "world": world,
                    "seed": seed,
                    "sd_y": c["signal"]["sd_y"],
                    "effect_share": c["signal"]["effect_share"],
                    "within_share": c["signal"]["within_basket_share"],
                    "noise_share": c["signal"]["noise_share"],
                    "ceiling": c["observability"]["amplification_ceiling"],
                    "baskets": sum(c["size"]["baskets"].values()),
                    "basket_lines": sum(c["size"]["basket_lines"].values()),
                    "single_lines": sum(c["size"]["single_lines"].values()),
                    "mean_basket_size": c["size"]["mean_basket_size"],
                    "test_stress_days": c["size"]["stress_days"]["test"],
                }
            )
    return pd.DataFrame(rows)


def numbers(runs_df, scores, attributes, cards, interaction_r, out: Path) -> None:
    """Every number the text quotes, as ``\\num{key}``."""
    values: dict[str, str] = {}
    metrics = {
        "within": ("within_r", 3),
        "rmse": ("rmse_basket", 2),
        "twin": ("twin_r", 3),
        "amp": ("amplification", 2),
        "abs": ("abs_effect", 2),
        "dose": ("dose_r", 3),
        "netting": ("netting_r", 3),
        "slope": ("slope", 2),
    }
    grouped = runs_df.groupby(["setting", "world", "model"])
    for (suffix, world, model), block in grouped:
        tag = world + suffix.replace("_", "-")
        for key, (column, digits) in metrics.items():
            v = block[column].dropna()
            if not v.empty:
                values[f"{tag}/{model}/{key}"] = f"{v.mean():.{digits}f}"
                values[f"{tag}/{model}/{key}/min"] = f"{v.min():.{digits}f}"
                values[f"{tag}/{model}/{key}/max"] = f"{v.max():.{digits}f}"
    for (suffix, name), block in scores.groupby(["setting", "encoding"]):
        tag = "emb" + suffix.replace("_", "-")
        for column in ("purity", "linear"):
            values[f"{tag}/{name}/{column}"] = f"{block[column].mean():.2f}"
            values[f"{tag}/{name}/{column}/min"] = f"{block[column].min():.2f}"
            values[f"{tag}/{name}/{column}/max"] = f"{block[column].max():.2f}"
    values["emb/attributes/purity"] = f"{attributes.mean():.2f}"
    values["emb/chance"] = f"{scores['chance'].mean():.3f}"
    for world, block in cards.groupby("world"):
        values[f"{world}/card/effect-share"] = f"{100 * block['effect_share'].mean():.0f}"
        values[f"{world}/card/within-share"] = f"{100 * block['within_share'].mean():.0f}"
        values[f"{world}/card/ceiling/min"] = f"{block['ceiling'].min():.2f}"
        values[f"{world}/card/ceiling/max"] = f"{block['ceiling'].max():.2f}"
    values["card/baskets"] = f"{cards['baskets'].mean():,.0f}".replace(",", "{,}")
    values["card/basket-lines"] = f"{cards['basket_lines'].mean():,.0f}".replace(",", "{,}")
    values["card/single-lines"] = f"{cards['single_lines'].mean():,.0f}".replace(",", "{,}")
    values["card/basket-size"] = f"{cards['mean_basket_size'].mean():.0f}"
    values["card/test-stress-days/min"] = f"{cards['test_stress_days'].min()}"
    values["card/test-stress-days/max"] = f"{cards['test_stress_days'].max()}"
    for model, r in interaction_r.items():
        values[f"show/W2/{model}/within"] = f"{r:.2f}"

    # Differences and seed counts the text relies on.
    main = runs_df[runs_df["setting"] == ""].set_index(["world", "model", "seed"]).sort_index()

    def per_seed(world: str, model: str, column: str) -> np.ndarray:
        return main.loc[(world, model), column].sort_index().to_numpy()

    for world in ("W3", "W5"):
        for a, b in (
            ("cabin_ij", "cabin_i"),
            ("cabin_ij", "cabin_ig"),
            ("cabin_ij", "gbm_hand"),
            ("cabin", "cabin_ij"),
            ("cabin", "gbm_hand"),
        ):
            d = per_seed(world, a, "within_r") - per_seed(world, b, "within_r")
            values[f"{world}/{a}-{b}/within"] = f"{d.mean():.3f}"
            values[f"{world}/{a}-{b}/within/seeds"] = str(int((d > 0).sum()))
    for world in ("W1", "W2"):
        d = per_seed(world, "cabin_i", "within_r") - per_seed(world, "deepsets", "within_r")
        values[f"{world}/cabin_i-deepsets/within"] = f"{d.mean():.2f}"
        d = per_seed(world, "cabin_ij", "within_r") - per_seed(world, "cabin_i", "within_r")
        values[f"{world}/cabin_ij-cabin_i/within"] = f"{d.mean():.3f}"
        values[f"{world}/cabin_ij-cabin_i/within/min"] = f"{d.min():.3f}"
    for world in ("W1", "W2"):
        d = per_seed(world, "gbm_hand", "within_r") - per_seed(world, "cabin_i", "within_r")
        values[f"{world}/gbm_hand-cabin_i/within"] = f"{d.mean():.3f}"
    rivals = ["ridge_hand", "gbm_hand", "mlp", "deepsets", "settransformer"]
    rivals += ["cabin_i", "cabin_ig", "cabin_ij"]
    best = np.max([per_seed("W5", m, "within_r") for m in rivals], axis=0)
    margin = per_seed("W5", "cabin", "within_r") - best
    values["W5/cabin-best/within/min"] = f"{margin.min():.3f}"
    values["W5/cabin-best/within/seeds"] = str(int((margin > 0).sum()))
    default = scores[scores["setting"] == ""].pivot(
        index="seed", columns="encoding", values="purity"
    )
    gap = default["jepa"] - default[["spectral", "principal_components"]].max(axis=1)
    values["emb/jepa-classical/min"] = f"{gap.min():.2f}"
    values["emb/jepa-classical/seeds"] = str(int((gap > 0).sum()))
    lines = [
        "% Generated by paper/make_figures.py from the study's outputs. Do not edit.",
        r"\makeatletter",
    ]
    lines += [rf"\@namedef{{num@{k}}}{{{v}}}" for k, v in sorted(values.items())]
    lines += [r"\makeatother", ""]
    (out / "numbers.tex").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    figures, tables = HERE / "figures", HERE / "tables"
    figures.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    style()

    runs_df = load(args.runs)
    scores = embedding_scores(args.runs)
    attributes = attribute_purity()
    cards = world_cards()

    fig_overview(runs_df, figures)
    interaction_r = fig_interaction(args.runs, figures)
    fig_embeddings(scores, attributes, device, figures)
    fig_fusion(scores, figures)
    fig_twin(args.runs, figures)
    fig_sweeps(args.runs, figures)
    w4 = cards[cards["world"] == "W4"]["ceiling"].to_numpy()
    fig_stress(runs_df, w4, figures)

    table_results(runs_df, tables)
    table_probes(runs_df, tables)
    table_embeddings(scores, attributes, tables)
    table_settings(runs_df, tables)
    numbers(runs_df, scores, attributes, cards, interaction_r, HERE)
    print(f"figures in {figures}, tables in {tables}, numbers in {HERE / 'numbers.tex'}")


if __name__ == "__main__":
    main()
