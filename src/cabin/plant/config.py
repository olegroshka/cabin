"""Configuration of a PLANT world.

A world is fully determined by a :class:`WorldConfig` and an integer seed. Every field is a
plain value, so a configuration round-trips through JSON and can be overridden from the
command line with dotted paths, e.g. ``cost.noise_bps=3`` or ``cost.terms.sector_net.beta=15``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from typing import Any, Literal

TermOn = Literal["sector", "bucket", "rating", "issuer", "cluster", "tenor"]


@dataclass(frozen=True)
class Term:
    """One planted composition mechanism.

    For line ``i`` of basket ``P`` the term reads a leave-one-out, risk-weighted similarity
    share of the rest of the basket::

        x_i = sum_{j in P, j != i} w_j k(i, j) [s_i s_j]  /  sum_{j in P, j != i} w_j

    where ``w`` is DV01, ``k`` is attribute equality (for ``on="tenor"``, a Laplace kernel
    on log tenor with scale ``length``) and the side product ``s_i s_j`` is included when
    ``netted``, so that opposite-side exposure offsets same-side exposure as in a hedge.
    The term contributes the hinge::

        beta * max(0, x_i - tau) / (1 - tau)

    so ``beta`` is the cost, in bps, of a fully crowded line and ``tau`` is the share at
    which crowding starts to cost. ``on="cluster"`` reads the latent holder-base cluster,
    which no model observes.
    """

    name: str
    on: TermOn
    beta: float
    tau: float = 0.0
    netted: bool = False
    length: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.tau < 1.0:
            raise ValueError(f"term {self.name!r}: tau must be in [0, 1)")
        if (self.on == "tenor") != (self.length > 0):
            raise ValueError(f"term {self.name!r}: length > 0 is required for, and only for, tenor")


@dataclass(frozen=True)
class UniverseConfig:
    """Bonds, their observed attributes and the latent holder-base cluster."""

    n_bonds: int = 800
    n_issuers: int = 200
    n_sectors: int = 8
    n_clusters: int = 8
    cluster_sector_alignment: float = 0.0  # P(cluster is a function of sector); 0 = independent
    twin_fraction: float = (
        0.25  # share of bonds in twin pairs: same observed attributes, other cluster
    )
    rating_probs: tuple[float, ...] = (0.03, 0.12, 0.30, 0.35, 0.12, 0.08)  # AAA .. B
    tenor_range: tuple[float, float] = (1.0, 30.0)  # years, log-uniform
    bucket_edges: tuple[float, ...] = (3.0, 7.0, 15.0)  # maturity buckets on tenor
    outstanding_median: float = 5e8
    outstanding_sigma: float = 0.6


@dataclass(frozen=True)
class MarketConfig:
    """Calendar, the hidden stress regime, the market series a model sees, and daily marks."""

    history_days: int = 120  # days with marks only, before trading starts (all training-period)
    trading_days: int = 250
    p_enter_stress: float = 0.06  # stationary stress share 0.06 / 0.26 = 0.23
    p_exit_stress: float = 0.20  # stress spells last 5 days on average
    min_stress_days: int = 5  # per trading split
    stress_share_band: float = 0.10  # per-split stress share within this of the stationary share
    n_signals: int = 2  # observed series that track the regime
    n_distractors: int = 2  # observed series unrelated to anything
    signal_noise: float = 0.3  # stationary sd of a signal's noise around the regime
    signal_ar: float = 0.8
    distractor_ar: float = 0.97  # slow, trending series: a realistic trap
    market_beta: float = 1.0  # loading of daily returns on the market factor
    comove_beta: float = 0.2  # loading on the latent cluster factor: co-movement observability
    mark_vol_bps: float = 25.0


@dataclass(frozen=True)
class FlowConfig:
    """Portfolio baskets and single-line trades."""

    baskets_per_day: float = 6.0
    basket_size: tuple[int, int] = (8, 40)
    singles_per_day: float = 60.0
    theme_sector: float = 0.35  # P(basket concentrates on the seed bond's sector)
    theme_bucket: float = 0.20  # ... on its maturity bucket
    theme_cluster: float = 0.20  # ... on its latent cluster: co-trade observability
    concentration: tuple[float, float] = (0.3, 1.0)  # share of themed picks, uniform per basket
    buy_share_beta: float = 0.5  # basket buy share ~ Beta(a, a); a < 1 favours one-sided lists
    notional_median: float = 2e6
    notional_sigma: float = 0.8
    notional_clip: tuple[float, float] = (1e5, 5e7)


@dataclass(frozen=True)
class CostConfig:
    """Cost in bps: base(line) + kappa(regime) * sum(terms) + noise."""

    rating_bps: tuple[float, ...] = (4.0, 6.0, 9.0, 14.0, 24.0, 38.0)
    tenor_bps: float = 0.4  # per year
    size_bps: float = 1.5  # per log(notional / 1mm)
    liquidity_bps: float = 2.0  # per -log(outstanding / liquidity_ref)
    liquidity_ref: float = 5e8
    sell_bps: float = 2.0
    cluster_premium_sd: float = 0.0  # latent per-cluster level shift
    stress_base_bps: float = 0.0  # level shift on stress days
    stress_amplification: float = 1.0  # kappa on stress days (1 on calm days)
    terms: tuple[Term, ...] = ()
    noise_bps: float = 4.0


@dataclass(frozen=True)
class SplitConfig:
    """Chronological split of trading days into whole-day train / val / test blocks."""

    train: float = 0.6
    val: float = 0.2


@dataclass(frozen=True)
class WorldConfig:
    name: str
    description: str
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    split: SplitConfig = field(default_factory=SplitConfig)

    def __post_init__(self) -> None:
        if len(self.cost.rating_bps) != len(self.universe.rating_probs):
            raise ValueError("cost.rating_bps needs one entry per rating in universe.rating_probs")
        themes = self.flow.theme_sector + self.flow.theme_bucket + self.flow.theme_cluster
        if themes > 1.0:
            raise ValueError("flow theme probabilities sum to more than 1")
        if self.split.train + self.split.val >= 1.0:
            raise ValueError("split leaves no test days")
        names = [t.name for t in self.cost.terms]
        if len(set(names)) != len(names):
            raise ValueError("term names must be unique")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldConfig:
        cost = {k: _tuples(v) for k, v in data["cost"].items() if k != "terms"}
        return cls(
            name=data["name"],
            description=data["description"],
            universe=UniverseConfig(**{k: _tuples(v) for k, v in data["universe"].items()}),
            market=MarketConfig(**data["market"]),
            flow=FlowConfig(**{k: _tuples(v) for k, v in data["flow"].items()}),
            cost=CostConfig(**cost, terms=tuple(Term(**t) for t in data["cost"]["terms"])),
            split=SplitConfig(**data["split"]),
        )


def with_overrides(cfg: WorldConfig, overrides: Iterable[str]) -> WorldConfig:
    """Apply ``path=value`` overrides; values are parsed as JSON, else kept as strings."""
    for item in overrides:
        path, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not of the form path=value")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        cfg = _set(cfg, path.strip().split("."), value)
    return cfg


def _set(obj: Any, path: list[str], value: Any) -> Any:
    head, *rest = path
    if isinstance(obj, tuple) and obj and all(isinstance(t, Term) for t in obj):
        names = [t.name for t in obj]
        if head not in names:
            raise KeyError(f"no term named {head!r}; terms are {names}")
        i = names.index(head)
        return (*obj[:i], _set(obj[i], rest, value), *obj[i + 1 :])
    if not is_dataclass(obj) or head not in {f.name for f in fields(obj)}:
        raise KeyError(f"unknown config field {head!r}")
    current = getattr(obj, head)
    new = _set(current, rest, value) if rest else _coerce(value, current)
    return replace(obj, **{head: new})


def _coerce(value: Any, current: Any) -> Any:
    if isinstance(current, tuple) and current and isinstance(current[0], Term):
        return tuple(Term(**t) for t in value)
    if isinstance(current, tuple):
        return _tuples(value)
    if isinstance(current, float) and isinstance(value, int):
        return float(value)
    return value


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value
