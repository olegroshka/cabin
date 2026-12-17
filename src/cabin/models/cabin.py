"""CABIN, Context-Aware Basket INteractions: the cost model of the paper (Figure 1a).

The cost of line ``i`` in basket ``P`` on day ``t`` is a base part plus a composition part,

    c_i = B(x_i, c_t) + 1[|P| > 1] G(x_i, P, c_t),

so a line traded alone gets the base part only, and the composition effect of a basket on a
line is the model's prediction in the basket minus its prediction for the line alone.

* The composition part reads the basket through learned similarity shares
  (:class:`SimilarityShares`): the risk-weighted share of the rest of the basket that is
  similar to the line, and its side-netted version, under ``H`` learned similarities.
* A bond's representation ``z_i = phi(a_i) + Dropout(psi(e_i))`` adds a dropped-out relational
  branch, fed by the label-free JEPA embedding ``e_i`` of :mod:`cabin.models.jepa`, to an
  encoding of its attributes ``a_i``.
* Market state ``c_t`` modulates the composition part through FiLM, ``(1 + gamma) h + beta``.

The neural baselines are this network with another basket reader or relational branch
(:mod:`cabin.models.baselines`), so they differ from CABIN only in what the paper compares.
:data:`cabin.models.NET_MODELS` names every variant.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from cabin.graph import VIEWS, Graph
from cabin.models.baselines import DeepSets, MessagePassing, NoBasket, SetTransformer
from cabin.models.jepa import EVIDENCE
from cabin.models.layers import Batch, mlp, pad, unpad

Basket = Literal["none", "pool", "attention", "interaction"]
Context = Literal["concat", "film"]
Relations = Literal["none", "jepa", "graph"]


@dataclass(frozen=True)
class NetConfig:
    basket: Basket = "interaction"  # how a line reads its basket; "interaction" is CABIN's
    relations: Relations = "none"  # relational branch: none, JEPA embedding, message passing
    context: Context = "concat"  # how market state enters the composition part
    hidden: int = 64
    similarity_heads: int = 8  # interaction: number of learned similarities H
    similarity_dim: int = 16  # interaction: width d of each similarity's query and key
    leave_one_out: bool = True  # interaction: exclude the line itself from its basket
    risk_weighted: bool = True  # interaction: weight basket members by DV01
    relation_dropout: float = 0.5  # on the relational branch of the bond representation
    evidence: tuple[str, ...] = EVIDENCE  # jepa: what the embedding is learned from
    embedding_dim: int = 16  # jepa
    embedding_steps: int = 3000  # jepa
    dim: int = 32  # deep sets and set transformer: width of the basket representation
    attention_layers: int = 2  # set transformer
    heads: int = 4  # set transformer
    views: tuple[str, ...] = VIEWS  # message passing: relation graphs
    graph_layers: int = 2  # message passing
    neighbours: int = 10  # message passing
    spectral_dim: int = 16  # message passing


class SimilarityShares(nn.Module):
    """Learned similarity shares, CABIN's basket reader.

    Head ``h`` scores bonds ``i`` and ``j`` by ``k_h(i, j) = sigmoid(<Q_h z_i, K_h z_j> /
    sqrt(d))``, and line ``i`` reads

        share_h(i) = sum_{j != i} w_j k_h(i, j) / sum_{j != i} w_j
        net_h(i)   = s_i sum_{j != i} w_j s_j k_h(i, j) / sum_{j != i} w_j

    with DV01 weights ``w`` and sides ``s``: the risk-weighted share of the rest of the basket
    that is similar to the line, and its side-netted version, in which opposite-side exposure
    offsets same-side exposure as in a hedge. Unlike attention, the similarities do not compete
    for weight across the basket, so a share measures how much of the basket is similar.
    """

    def __init__(
        self, hidden: int, heads: int, dim: int, leave_one_out: bool, risk_weighted: bool
    ) -> None:
        super().__init__()
        self.heads, self.dim = heads, dim
        self.d_out = 2 * heads
        self.norm = nn.LayerNorm(hidden)
        self.query = nn.Linear(hidden, heads * dim)
        self.key = nn.Linear(hidden, heads * dim)
        self.leave_one_out = leave_one_out
        self.risk_weighted = risk_weighted

    def forward(self, x: Tensor, z: Tensor, batch: Batch) -> Tensor:
        e, mask = pad(self.norm(z), batch.index)
        n_baskets, width, _ = e.shape
        q = self.query(e).view(n_baskets, width, self.heads, self.dim).transpose(1, 2)
        k = self.key(e).view(n_baskets, width, self.heads, self.dim).transpose(1, 2)
        similarity = torch.sigmoid(q @ k.transpose(-1, -2) / self.dim**0.5)  # (b, h, i, j)

        w = batch.weight[batch.index.clamp_min(0)] * mask
        if not self.risk_weighted:
            w = mask.to(e.dtype)
        s = batch.side[batch.index.clamp_min(0)] * mask
        if self.leave_one_out:
            similarity = similarity * (1.0 - torch.eye(width, device=e.device))
            total = w.sum(1, keepdim=True) - w
        else:
            total = w.sum(1, keepdim=True).expand_as(w)
        total = total.clamp_min(1e-6).unsqueeze(1)  # (b, 1, i)
        share = (similarity * w[:, None, None, :]).sum(-1) / total
        net = s[:, None, :] * (similarity * (w * s)[:, None, None, :]).sum(-1) / total
        features = torch.cat([share, net], dim=1).transpose(1, 2)  # (b, i, 2h)
        return unpad(features, batch.index, x.shape[0])


class CABIN(nn.Module):
    """The cost network. With the default configuration's basket reader it is CABIN; see the
    module docstring for the parts and :class:`NetConfig` for the options."""

    def __init__(
        self,
        cfg: NetConfig,
        bond_features: Tensor,
        market_features: Tensor,
        n_line: int,
        relation: Tensor | Graph | None = None,
    ) -> None:
        super().__init__()
        h = cfg.hidden
        self.cfg = cfg
        self.register_buffer("bond_features", bond_features)
        self.register_buffer("market_features", market_features)
        # the order in which modules are created fixes their initialisation under a seed
        self.attributes = mlp(bond_features.shape[1], h, h)  # phi
        self.relations: nn.Module | None = None  # psi
        if cfg.relations == "jepa":
            if not isinstance(relation, Tensor):
                raise ValueError("relations='jepa' needs a bond embedding")
            self.register_buffer("relation_input", relation)
            self.relations = mlp(relation.shape[1], h, h)
        elif cfg.relations == "graph":
            if not isinstance(relation, Graph):
                raise ValueError("relations='graph' needs a Graph")
            encoding = torch.as_tensor(relation.encoding)
            self.register_buffer("relation_input", torch.cat([bond_features, encoding], dim=1))
            adjacency = torch.as_tensor(relation.adjacency)
            self.relations = MessagePassing(
                self.relation_input.shape[1], h, adjacency, cfg.graph_layers
            )
        self.relation_dropout = nn.Dropout(cfg.relation_dropout)

        self.line = mlp(h + n_line, h, h)  # x_i from z_i, side and size
        self.market = mlp(market_features.shape[1], h, h)  # c_t
        self.base = mlp(2 * h, h, 1)  # B(x_i, c_t)
        self.reader = basket_reader(cfg)
        concat = h if cfg.context == "concat" else 0
        self.composition = mlp(h + self.reader.d_out + concat, h, h)
        self.film = nn.Linear(h, 2 * h) if cfg.context == "film" else None
        self.out = nn.Linear(h, 1)

    def bond_representation(self) -> Tensor:
        """``z = phi(a) + Dropout(psi(e))`` for every bond."""
        z = self.attributes(self.bond_features)
        if self.relations is not None:
            z = z + self.relation_dropout(self.relations(self.relation_input))
        return z

    def forward(self, batch: Batch) -> Tensor:
        z = self.bond_representation()[batch.bond]
        x = self.line(torch.cat([z, batch.line], dim=1))
        c = self.market(self.market_features[batch.day])
        base = self.base(torch.cat([x, c], dim=1)).squeeze(1)

        parts = [x, self.reader(x, z, batch)]
        if self.film is None:
            parts.append(c)
        hidden = nn.functional.gelu(self.composition(torch.cat(parts, dim=1)))
        if self.film is not None:
            gamma, beta = self.film(c).chunk(2, dim=1)
            hidden = hidden * (1.0 + gamma) + beta
        composition = self.out(hidden).squeeze(1)
        return base + batch.in_basket * composition

    def view_weights(self) -> dict[str, list[float]] | None:
        """Learned fusion weight of each relational view, per message-passing layer."""
        if not isinstance(self.relations, MessagePassing):
            return None
        weights = self.relations.view_weights()
        return {view: [w[i] for w in weights] for i, view in enumerate(self.cfg.views)}


def basket_reader(cfg: NetConfig) -> nn.Module:
    if cfg.basket == "none":
        return NoBasket()
    if cfg.basket == "pool":
        return DeepSets(cfg.hidden, cfg.dim)
    if cfg.basket == "attention":
        return SetTransformer(cfg.hidden, cfg.dim, cfg.attention_layers, cfg.heads)
    return SimilarityShares(
        cfg.hidden, cfg.similarity_heads, cfg.similarity_dim, cfg.leave_one_out, cfg.risk_weighted
    )
