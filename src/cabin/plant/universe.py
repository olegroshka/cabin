"""The bond universe: observed attributes, the latent holder-base cluster and twin pairs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from cabin.plant.config import UniverseConfig

YIELD = 0.05  # flat yield used to turn tenor into duration


def duration(tenor: np.ndarray) -> np.ndarray:
    """Modified duration of a par bond at a flat continuously-compounded yield."""
    return (1.0 - np.exp(-YIELD * tenor)) / YIELD


def make_universe(
    cfg: UniverseConfig, rng: np.random.Generator, latent_rng: np.random.Generator
) -> pd.DataFrame:
    """One row per bond.

    Observed: issuer, sector, rating, maturity bucket, tenor, duration, outstanding.
    Hidden (``true_`` prefix): the holder-base cluster, and for twins the bond id of the twin.
    A twin copies every observed attribute of its partner but sits in a different cluster,
    so the only way to tell the two apart is through their relations. Bond ids are shuffled
    and carry no information. The cluster draws use their own stream, so changing the
    sector alignment moves clusters and nothing else.
    """
    n_pairs = int(cfg.n_bonds * cfg.twin_fraction) // 2
    n_base = cfg.n_bonds - n_pairs
    if n_pairs and cfg.n_clusters < 2:
        raise ValueError("twins need at least two clusters")

    issuer_sector = rng.integers(cfg.n_sectors, size=cfg.n_issuers)
    issuer_rating = rng.choice(len(cfg.rating_probs), size=cfg.n_issuers, p=cfg.rating_probs)
    issuer = rng.integers(cfg.n_issuers, size=n_base)
    low, high = np.log(cfg.tenor_range)
    tenor = np.exp(rng.uniform(low, high, size=n_base))
    outstanding = cfg.outstanding_median * np.exp(rng.normal(0.0, cfg.outstanding_sigma, n_base))
    partner = rng.choice(n_base, size=n_pairs, replace=False)
    order = rng.permutation(cfg.n_bonds)  # new bond id -> old row

    sector = issuer_sector[issuer]
    aligned = latent_rng.random(n_base) < cfg.cluster_sector_alignment
    free = latent_rng.integers(cfg.n_clusters, size=n_base)
    cluster = np.where(aligned, sector % cfg.n_clusters, free)
    shift = latent_rng.integers(1, cfg.n_clusters, size=n_pairs) if n_pairs else 0
    twin_cluster = (cluster[partner] + shift) % cfg.n_clusters

    rows = np.r_[np.arange(n_base), partner]  # old row -> attribute source
    twin = np.full(cfg.n_bonds, -1)
    twin[partner] = n_base + np.arange(n_pairs)
    twin[n_base:] = partner
    new_id = np.empty(cfg.n_bonds, dtype=np.int64)
    new_id[order] = np.arange(cfg.n_bonds)

    src = rows[order]
    twin_old = twin[order]
    bonds = pd.DataFrame(
        {
            "bond_id": np.arange(cfg.n_bonds),
            "issuer": issuer[src],
            "sector": sector[src],
            "rating": issuer_rating[issuer[src]],
            "bucket": np.searchsorted(cfg.bucket_edges, tenor[src], side="right"),
            "tenor": tenor[src],
            "duration": duration(tenor[src]),
            "outstanding": outstanding[src],
            "true_cluster": np.r_[cluster, twin_cluster][order],
            "true_twin": np.where(twin_old >= 0, new_id[np.maximum(twin_old, 0)], -1),
        }
    )
    return bonds
