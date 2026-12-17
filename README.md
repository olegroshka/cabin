# CABIN and PLANT

**CABIN** (Context-Aware Basket INteractions) studies how to learn the cost of trading a
bond as part of a portfolio, where the cost of each line depends on what else is in the
basket, on how bonds relate to each other, and on market conditions.

**PLANT** (Planted Liquidity And Network Testbed) is the simulator and evaluation protocol
behind it. Real trade data has no ground truth for composition effects, so claims that a
model "uses the portfolio" cannot be checked there. PLANT plants known effects, keeps the
truth for every line, and provides counterfactual probes that isolate each mechanism.

> Status: research code accompanying a paper in preparation. Hypotheses are
> pre-registered in [HYPOTHESES.md](HYPOTHESES.md).

## Quick start

```bash
uv sync --extra cu128        # or --extra cpu; the simulator alone needs neither
uv run plant worlds                                  # list the world ladder
uv run plant generate W3 --seed 0 --out data/W3      # simulate a world and print its card
uv run cabin run W3 cabin --seed 0 --out runs/demo   # fit one model, run every probe
uv run cabin grid --seeds 1 2 3 4 5 --out runs/main  # all worlds x all models; resumes
uv run cabin summary runs/main                       # results table
uv run pytest                                        # invariant tests
```

```python
from cabin.plant import generate, get_world, observed
from cabin.plant.probes import twin_swap

world = generate(get_world("W3"), seed=0)
trades = observed(world.trades)  # what a model may see
probe = twin_swap(world)  # counterfactual baskets with exact truth
```

## Reproduce the study

Settings were fixed on development seeds (0, 100, 101); the study runs world seeds 1-5.
On one RTX 3090 it takes about two and a half hours.

```bash
M="oracle ridge ridge_hand gbm_hand mlp deepsets settransformer cabin_i cabin_ij cabin cabin_ig"
V="cabin_i cabin_ij cabin_ij_baskets cabin_ij_days"
S="--seeds 1 2 3 4 5"
uv run cabin grid $S --models $M --out runs/main
uv run cabin grid --worlds W3 $S --models cabin_ij_baskets cabin_ij_days --out runs/main
uv run cabin grid --worlds W3 $S --models $V --set market.comove_beta=0 --out runs/main_cotrade_only
uv run cabin grid --worlds W3 $S --models $V --set flow.theme_cluster=0 --out runs/main_comove_only
uv run cabin embeddings W3 $S --out runs/main_emb
uv run cabin embeddings W3 $S --set market.comove_beta=0 --out runs/main_emb_cotrade_only
uv run cabin embeddings W3 $S --set flow.theme_cluster=0 --out runs/main_emb_comove_only
uv run cabin summary runs/main       # every model on every world, mean +/- sd over seeds
uv run cabin verdicts runs           # the hypotheses in HYPOTHESES.md, condition by condition
```

## Build the paper

The figures, tables and every number quoted in the text are generated from `runs/`;
the LaTeX source in `paper/` reads them, so nothing is typed by hand. Building needs a TeX
distribution with `latexmk` and the XCharter fonts.

```bash
uv sync --extra cu128 --group paper
uv run python paper/make_figures.py --runs runs   # figures/, tables/, numbers.tex
cd paper && latexmk -pdf main.tex
```

## The world ladder

Each world adds one ingredient. For a given seed all worlds share the same bonds, market
series, marks, trades and noise draws, so comparisons across worlds are paired.

| World | Planted | Tests |
|---|---|---|
| W0 | no composition effect | false positives |
| W1 | linear crowding on sector and maturity bucket | line x basket interaction |
| W2 | threshold, side-netted sector crowding; netted curve proximity | learned vs hand-built features |
| W3 | W2 + netted crowding on a latent holder cluster | relations: learned concepts |
| W4 | W2, amplified on stress days | market conditioning |
| W5 | W3 + W4 + latent premium + stress level shift | everything at once |

The latent cluster is never observed. It shows only through **co-trading** (some baskets
concentrate on a cluster) and **co-movement** (daily marks load on a cluster factor). The
stress regime is never observed either; models see noisy signal series mixed with
distractors, under uninformative names.

## Models

CABIN is in [`src/cabin/models/cabin.py`](src/cabin/models/cabin.py): the cost network and
its similarity-shares layer. Its label-free bond embedding is in
[`src/cabin/models/jepa.py`](src/cabin/models/jepa.py), and the neural baselines (Deep Sets,
Set Transformer, message passing) are in
[`src/cabin/models/baselines.py`](src/cabin/models/baselines.py).

Every neural model predicts `base(line, market) + in_basket * composition(line, basket,
market)`, so a line traded alone has no composition effect by construction, and models
differ only in how a line sees its basket.

| Model | Basket | Relations | Market context |
|---|---|---|---|
| `ridge` | none | - | linear |
| `ridge_hand`, `gbm_hand` | hand-built: per-attribute shares, side-netted shares, size, risk share | - | linear / trees |
| `mlp` | none | - | concatenated |
| `deepsets` | one mean-pooled basket embedding | - | concatenated |
| `settransformer` | self-attention among basket lines | - | concatenated |
| `cabin_i` | learned similarity shares: leave-one-out, risk-weighted, with and without side netting | - | concatenated |
| `cabin_ij` | as `cabin_i` | label-free JEPA bond embedding (co-trading + co-movement) | concatenated |
| `cabin` | as `cabin_i` | label-free JEPA bond embedding | multiplicative (FiLM) |
| `cabin_ig` | as `cabin_i` | multi-view message passing over relation graphs | concatenated |
| `cabin_ij_baskets`, `cabin_ij_days` | as `cabin_i` | JEPA embedding from one kind of evidence | concatenated |
| `oracle` | the planted cost function | | |

A model's estimated composition effect for a line is its prediction for the line in its
basket minus its prediction for the line traded alone; the probes compare it with the
planted effect.

Relations enter through a separate, dropped-out branch of each bond's representation. The
JEPA embedding is learned without costs or labels: a linear encoder
sees a bond's co-trade profile over a random half of the training baskets and its returns
over a random half of the days, and a predictor maps it to the embedding of the other half;
SIGReg keeps the embeddings from collapsing. `cabin embeddings W3 --out runs/emb` reports how
much of the latent cluster each bond encoding recovers.

## Design rules

* Ground truth lives in `true_*` columns; `observed()` removes it.
* Relations (co-trade, co-movement) are built from the training period only.
* Splits are chronological and cut whole days.
* One function computes leave-one-out basket shares for the simulator, the probes and the
  hand-built baseline features, so they cannot drift apart.
* Every world gets a card: signal budget, learnability by a linear model on hand-built
  features, observability of the latent structure, and the noise floor.
* Models are fitted on an `ObservedWorld`, which holds no ground truth; batches keep
  baskets whole; model selection uses validation RMSE on observed costs only.
* Training is deterministic: the same results on CPU and GPU, run after run.

## Layout

```
src/cabin/plant/   PLANT: config, worlds, universe, market, flow, effects, cost, world,
                   relations, features, probes, metrics, card, cli
src/cabin/models/  cabin (CABIN), jepa (bond embedding), baselines (neural), tabular
                   (linear, boosted trees), layers, fit (training), the model ladder
src/cabin/         data (observed world, features), graph (relation graphs, spectral
                   encodings), evaluate, experiment, verdicts (hypothesis checks), cli
tests/             invariants of the simulator, probes, relations, metrics and models
paper/             LaTeX source, figure script, generated figures, tables and numbers
```

## License

Apache License 2.0. Copyright 2026 Oleg Roshka.
