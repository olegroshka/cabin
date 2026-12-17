import json

import pytest

from cabin.experiment import run_dir
from cabin.verdicts import CONDITIONS, SEEDS, to_markdown, verdicts

DEFAULT = {"within": 0.5, "rmse": 5.0, "twin": 0.0, "amplification": 1.0, "abs": 0.1}

# Values under which every condition holds on every seed.
PASSING = {
    ("default", "W1", "cabin_i"): {"within": 0.9},
    ("default", "W1", "cabin_ij"): {"within": 0.9},
    ("default", "W2", "cabin_i"): {"within": 0.9},
    ("default", "W2", "cabin_ij"): {"within": 0.9},
    ("default", "W2", "gbm_hand"): {"within": 0.9},
    ("default", "W3", "cabin_i"): {"within": 0.7},
    ("default", "W3", "cabin_ij"): {"within": 0.8, "twin": 0.7},
    ("default", "W4", "cabin"): {"amplification": 2.0},
    ("default", "W4", "cabin_ij"): {"amplification": 1.5},
    ("default", "W5", "cabin"): {"within": 0.9, "rmse": 4.0},
}
MODELS = {
    "default": {
        "W0": ["cabin"],
        "W1": ["cabin_i", "cabin_ij", "deepsets"],
        "W2": ["cabin_i", "cabin_ij", "deepsets", "gbm_hand"],
        "W3": ["cabin_i", "cabin_ij"],
        "W4": ["cabin", "cabin_ij"],
        "W5": [
            "cabin",
            "ridge",
            "ridge_hand",
            "gbm_hand",
            "mlp",
            "deepsets",
            "settransformer",
            "cabin_i",
            "cabin_ij",
            "cabin_ig",
        ],
    },
    "cotrade_only": {"W3": ["cabin_ij", "cabin_ij_baskets", "cabin_ij_days"]},
    "comove_only": {"W3": ["cabin_ij", "cabin_ij_baskets", "cabin_ij_days"]},
}
SUFFIX = {"default": "", "cotrade_only": "_cotrade_only", "comove_only": "_comove_only"}


def _write(runs, changes=None):
    """A fake study tree; ``changes`` maps (setting, world, model, seed) to metric values."""
    changes = changes or {}
    for setting, worlds in MODELS.items():
        for world, models in worlds.items():
            for model in models:
                for seed in SEEDS:
                    v = {
                        **DEFAULT,
                        **PASSING.get((setting, world, model), {}),
                        **changes.get((setting, world, model, seed), {}),
                    }
                    record = {
                        "effect": {"within": v["within"], "mean_abs_est": v["abs"]},
                        "twin": {"corr": v["twin"]},
                        "regime": {"est_amplification": v["amplification"]},
                        "dose": {"corr": 0.95},
                        "netting": {"corr": 0.95},
                        "prediction": {"rmse_basket": v["rmse"]},
                    }
                    path = run_dir(runs / f"main{SUFFIX[setting]}", world, seed, model)
                    path.mkdir(parents=True)
                    (path / "metrics.json").write_text(json.dumps(record))
        for seed in SEEDS:
            path = runs / f"main_emb{SUFFIX[setting]}" / "W3" / f"s{seed}"
            path.mkdir(parents=True)
            encodings = {"jepa": 0.9, "spectral": 0.5, "principal_components": 0.6}
            record = {"encodings": {k: {"purity": p} for k, p in encodings.items()}}
            (path / "embeddings.json").write_text(json.dumps(record))


def _passed(results, hypothesis):
    return all(v.passed for v in results if v.condition.hypothesis == hypothesis)


def test_every_condition_holds_on_a_passing_study(tmp_path):
    _write(tmp_path)
    results = verdicts(tmp_path)
    assert len(results) == len(CONDITIONS)
    assert all(v.passed and v.seeds_passing == len(SEEDS) for v in results)
    assert "| H6 | pass |" in to_markdown(results)


@pytest.mark.parametrize(("failing_seeds", "passed"), [((1,), True), ((1, 2), False)])
def test_a_condition_needs_four_of_five_seeds(tmp_path, failing_seeds, passed):
    # 0.05 below gbm_hand fails H2 on a seed (cabin_ij moves too, so H3 is untouched)
    changes = {
        ("default", "W2", model, s): {"within": 0.85}
        for s in failing_seeds
        for model in ("cabin_i", "cabin_ij")
    }
    _write(tmp_path, changes)
    results = verdicts(tmp_path)
    assert _passed(results, "H2") is passed
    assert all(_passed(results, h) for h in ("H1", "H3", "H3b", "H3c", "H4", "H5", "H6"))


def test_the_mean_must_hold_as_well(tmp_path):
    # one seed far out of the band drags the mean out although four seeds pass
    _write(tmp_path, {("default", "W4", "cabin", 1): {"amplification": 0.5}})
    results = verdicts(tmp_path)
    band = next(v for v in results if "in [1.8, 2.2]" in v.condition.text)
    assert band.seeds_passing == 4
    assert band.pooled < 0
    assert not band.passed


def test_beating_every_rival_is_strict(tmp_path):
    _write(tmp_path, {("default", "W5", "cabin_ij", s): {"within": 0.9} for s in SEEDS})
    assert not _passed(verdicts(tmp_path), "H6")
