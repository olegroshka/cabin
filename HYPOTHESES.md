# Pre-registered hypotheses

Written on 2026-12-16, after the simulator and models were built and tested, and before
any model was trained on a full-size world.

## Protocol

* **Development** uses world seed 0 (and seeds 100 and 101 for checks of the learned
  embeddings): debugging, training settings, calibration. Development results are not evidence
  and are not reported as such.
* **Confirmatory** runs use world seeds 1-5 and model seed 0, with every setting frozen at the
  commit that runs them. Every number in the paper comes from confirmatory runs.
* A condition **passes** if it holds for the mean over the five world seeds and for at least
  four of the five seeds individually.
* Every model is reported on every world, whatever the outcome. A failed hypothesis is
  reported as failed.
* Metrics are defined in `src/cabin/plant/metrics.py` and `src/cabin/evaluate.py`:
  `within` is the within-basket correlation of estimated and planted effects on held-out
  test baskets; `twin` is the correlation of estimated and true cost changes under the twin
  swap; `amplification` is the estimated stress/calm effect ratio (truth: 2.0).
* `cabin verdicts runs` checks every condition below, with the amendments applied, on the
  confirmatory outputs (`src/cabin/verdicts.py`).
* After the confirmatory run the model code was reorganised without changing what it
  computes: `models/net.py` became `models/cabin.py` (CABIN), `models/baselines.py` and
  `models/layers.py`, and `embed.py` became `models/jepa.py`. Retraining every neural model on
  W3, seed 1, with the reorganised code reproduces the confirmatory training histories, probes
  and metrics exactly. Paths in the amendments below refer to the old layout.

## Hypotheses

**H1. The interaction recovers line-level composition effects that basket-level pooling
cannot** (worlds W1, W2).
`cabin_i` within >= 0.80, and `cabin_i` within - `deepsets` within >= 0.10, in both worlds.

**H2. Learning the interaction needs no knowledge of the mechanism** (world W2).
`cabin_i` within >= `gbm_hand` within - 0.02, although `gbm_hand` is given side-netted
shares for every attribute. `cabin_i` dose-response and netting correlations >= 0.90.

**H3. Relations help exactly when the similarity that matters is latent** (worlds W1-W3).
In W3: `cabin_ig` twin >= 0.50 (models without relations cannot respond at all), and
`cabin_ig` within - `cabin_i` within >= 0.05. In W1 and W2: |`cabin_ig` within -
`cabin_i` within| <= 0.03, so relations do no harm when they have nothing to add.

**H3b. Fusing views finds whichever relation carries the evidence** (world W3, two
observability settings: co-trade only, `market.comove_beta=0`; co-movement only,
`flow.theme_cluster=0`).
In each setting, `cabin_ig` within >= max(`cabin_ig_cotrade`, `cabin_ig_comove`) within - 0.03.

**H4. Multiplicative conditioning recovers regime amplification** (world W4).
`cabin` amplification within [1.8, 2.2], and closer to 2.0 than `cabin_ig` (context by
concatenation).

**H5. No false positives** (world W0).
`cabin` mean |estimated effect| <= 0.5 bps on held-out test basket lines.

**H6. All of it at once** (world W5).
`cabin` within and basket-line RMSE beat every other non-oracle model.

## Amendments and development changes

Made during development on seed 0, before any confirmatory run.

1. **H4, indicator noise** (2026-12-16). With the original indicator noise (0.6), the regime
   is too uncertain from same-day signals for any model to recover more than a 1.44
   stress/calm ratio, so the band [1.8, 2.2] could not be reached by construction. The noise is
   now 0.3, which puts the recoverable ratio at 1.99. The world card reports this ceiling. The
   hypothesis is unchanged.
2. **CABIN interaction layer** (2026-12-16). The first design (products of a line's
   embedding with the pooled embedding of the rest of its basket) underfit on seed 0 (W1
   within 0.71, training error above the noise floor). It was replaced by learned
   similarity shares (W1 within 0.96). The hypotheses are unchanged.
3. **Relations** (2026-12-16). Message passing over relation graphs memorised bonds on seed 0:
   training error fell below the noise floor and W1 within dropped from 0.96 to 0.87. The
   relational component is now a separate, dropped-out branch of the bond representation
   (dropout 0.5), fed by a label-free JEPA embedding learned from co-trading and co-movement
   (`src/cabin/embed.py`). Its settings (two-view split of baskets and days, linear encoder,
   16 dimensions, SIGReg weight 10, 3000 steps) were chosen on the development seeds. Model
   names change accordingly: `cabin_ij` is CABIN with JEPA relations; `cabin` is `cabin_ij`
   with FiLM context; `cabin_ig` keeps message passing, in the same branch, as the comparison;
   `cabin_ij_baskets` and `cabin_ij_days` learn the embedding from one kind of evidence. In H3,
   H3b and H4, `cabin_ij` takes the place of `cabin_ig`, and the single-evidence models take
   the place of the single-view graph models. The thresholds are unchanged.
4. **New hypothesis H3c** (2026-12-16), added with amendment 3 and before any confirmatory
   run.

**H3c. A label-free JEPA embedding recovers the latent cluster better than classical
encodings** (world W3 and its two observability settings).
Cluster purity of the 10 nearest neighbours (cosine) of the `cabin_ij` embedding >= the larger
of (spectral encoding of the relation graphs, principal components of the training returns
kept above the Marchenko-Pastur edge and whitened) + 0.05, in the default W3 setting.
Reported, without a threshold, for the two observability settings.

5. **Training patience** (2026-12-16). On seed 0, the stress amplification of the market
   context is learned slowly: with early-stopping patience 20 the relational models stopped
   before it was. Every neural model now trains for up to 300 epochs with patience 60
   (previously 150 and 20). A scalar multiplicative gate in place of FiLM was tried and did
   not help, and was not adopted. The hypotheses are unchanged.

## Fixes after the freeze

1. **Empty basket batches** (2026-12-16). In the first confirmatory world (W0, seed 1) a
   training batch held only single lines, and the Set Transformer crashed on it. It now
   returns zero basket features for such a batch, as the other operators already did. No
   setting changed, and no finished run is affected: only `settransformer` reaches this code.
