"""The world ladder.

Each world adds one ingredient to the world it builds on, and all worlds share the same
bonds, calendar, market series and trades for a given seed: only the cost differs. Model
comparisons across worlds are therefore paired.

    W0 null         no composition effect                       false-positive control
    W1 linear       linear crowding on observed attributes      the interaction, sanity anchor
    W2 nonlinear    threshold and side-netted crowding,         learned vs hand-built features
                    continuous curve proximity
    W3 latent       W2 + crowding on the latent cluster         relational (graph) context
    W4 conditional  W2, amplified on stress days                market conditioning
    W5 full         W3 + W4 + latent premium + stress level     everything at once
"""

from __future__ import annotations

from dataclasses import replace

from cabin.plant.config import CostConfig, Term, WorldConfig

LINEAR = (
    Term("sector", on="sector", beta=12.0),
    Term("bucket", on="bucket", beta=6.0),
)
NONLINEAR = (
    Term("sector_net", on="sector", beta=20.0, tau=0.25, netted=True),
    Term("curve_net", on="tenor", beta=20.0, netted=True, length=0.3),
)
LATENT = (Term("holders_net", on="cluster", beta=16.0, netted=True),)

STRESS_AMPLIFICATION = 2.0


def _world(name: str, description: str, **cost: object) -> WorldConfig:
    return WorldConfig(name=name, description=description, cost=CostConfig(**cost))  # type: ignore[arg-type]


WORLDS: dict[str, WorldConfig] = {
    w.name: w
    for w in (
        _world("W0", "null: no composition effect"),
        _world("W1", "linear crowding on sector and maturity bucket", terms=LINEAR),
        _world("W2", "threshold, side-netted sector crowding and curve proximity", terms=NONLINEAR),
        _world(
            "W3", "W2 plus netted crowding on the latent holder cluster", terms=NONLINEAR + LATENT
        ),
        _world(
            "W4",
            "W2 with composition effects amplified on stress days",
            terms=NONLINEAR,
            stress_amplification=STRESS_AMPLIFICATION,
        ),
        _world(
            "W5",
            "W3 and W4 together, plus a latent cluster premium and a stress level shift",
            terms=NONLINEAR + LATENT,
            stress_amplification=STRESS_AMPLIFICATION,
            cluster_premium_sd=3.0,
            stress_base_bps=4.0,
        ),
    )
}


def get_world(name: str) -> WorldConfig:
    try:
        return WORLDS[name]
    except KeyError:
        raise KeyError(f"unknown world {name!r}; choose from {sorted(WORLDS)}") from None


def small(cfg: WorldConfig) -> WorldConfig:
    """A scaled-down copy of a world for tests and smoke runs."""
    return replace(
        cfg,
        universe=replace(cfg.universe, n_bonds=160, n_issuers=50, n_clusters=4, n_sectors=4),
        market=replace(
            cfg.market, history_days=40, trading_days=60, min_stress_days=2, stress_share_band=0.3
        ),
        flow=replace(cfg.flow, baskets_per_day=3.0, basket_size=(6, 16), singles_per_day=15.0),
    )
