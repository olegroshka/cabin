"""The neural model family.

Every model predicts ``cost = base(line, market) + in_basket * composition(line, basket,
market)``. A line traded alone gets the base, so its composition effect is zero by
construction, and models differ only in how a line sees its basket:

* ``none``         no basket information (the neural floor);
* ``pool``         Deep Sets: one mean-pooled basket embedding, the same for every line;
* ``attention``    Set Transformer: self-attention among the lines of a basket;
* ``interaction``  CABIN: learned similarity shares. Each head learns a bond-to-bond
                   similarity; the line reads the leave-one-out, risk-weighted share of the
                   rest of its basket that is similar to it, with and without side netting
                   (opposite-side exposure offsets same-side exposure, as in a hedge).

Options add bond relations through a separate, dropped-out branch of the bond representation
(``relations``): a label-free JEPA embedding learned from co-trading and co-movement
(``jepa``, see :mod:`cabin.embed`) or multi-view message passing over relation graphs
(``graph``). Another option chooses whether market context enters the composition part by
concatenation or multiplicatively (FiLM).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from cabin.embed import EVIDENCE
from cabin.graph import VIEWS, Graph

Basket = Literal["none", "pool", "attention", "interaction"]
Context = Literal["concat", "film"]
Relations = Literal["none", "jepa", "graph"]


@dataclass(frozen=True)
class NetConfig:
    basket: Basket = "interaction"
    relations: Relations = "none"
    context: Context = "concat"
    hidden: int = 64
    dim: int = 32  # width of the pooled / attention basket representation
    similarity_heads: int = 8  # interaction: number of learned similarities
    similarity_dim: int = 16  # interaction: width of each similarity's query and key
    leave_one_out: bool = True  # interaction: exclude the line itself from its basket
    risk_weighted: bool = True  # interaction: weight basket members by DV01
    attention_layers: int = 2
    heads: int = 4
    relation_dropout: float = 0.5  # on the relational branch of the bond representation
    evidence: tuple[str, ...] = EVIDENCE  # jepa: what the embedding is learned from
    embedding_dim: int = 16  # jepa
    embedding_steps: int = 3000  # jepa
    views: tuple[str, ...] = VIEWS  # graph: relation views
    graph_layers: int = 2
    neighbours: int = 10
    spectral_dim: int = 16


@dataclass
class Batch:
    """A set of whole baskets and single lines.

    ``index`` lists, per basket, the positions of its lines in the batch (padded with -1).
    """

    bond: Tensor  # (n,) long
    line: Tensor  # (n, n_line)
    day: Tensor  # (n,) long
    side: Tensor  # (n,)
    weight: Tensor  # (n,) DV01 / 1000
    in_basket: Tensor  # (n,) 1 for lines in baskets of two or more
    index: Tensor  # (baskets, max size) long
    y: Tensor | None = None  # (n,) standardised target


class BasketNet(nn.Module):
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
        self.register_buffer("node_features", bond_features)
        self.register_buffer("market_features", market_features)
        self.nodes = mlp(bond_features.shape[1], h, h)
        self.relation: nn.Module | None = None
        if cfg.relations == "jepa":
            if not isinstance(relation, Tensor):
                raise ValueError("relations='jepa' needs a bond embedding")
            self.register_buffer("relation_input", relation)
            self.relation = mlp(relation.shape[1], h, h)
        elif cfg.relations == "graph":
            if not isinstance(relation, Graph):
                raise ValueError("relations='graph' needs a Graph")
            encoding = torch.as_tensor(relation.encoding)
            self.register_buffer("relation_input", torch.cat([bond_features, encoding], dim=1))
            adjacency = torch.as_tensor(relation.adjacency)
            self.relation = GraphEncoder(
                self.relation_input.shape[1], h, adjacency, cfg.graph_layers
            )
        self.relation_dropout = nn.Dropout(cfg.relation_dropout)

        self.line = mlp(h + n_line, h, h)
        self.context = mlp(market_features.shape[1], h, h)
        self.base = mlp(2 * h, h, 1)
        self.op = _operator(cfg)
        concat = h if cfg.context == "concat" else 0
        self.comp_hidden = mlp(h + self.op.d_out + concat, h, h)
        self.film = nn.Linear(h, 2 * h) if cfg.context == "film" else None
        self.comp_out = nn.Linear(h, 1)

    def bond_representation(self) -> Tensor:
        node = self.nodes(self.node_features)
        if self.relation is not None:
            node = node + self.relation_dropout(self.relation(self.relation_input))
        return node

    def forward(self, batch: Batch) -> Tensor:
        z = self.bond_representation()[batch.bond]
        x = self.line(torch.cat([z, batch.line], dim=1))
        ctx = self.context(self.market_features[batch.day])
        base = self.base(torch.cat([x, ctx], dim=1)).squeeze(1)

        parts = [x, self.op(x, z, batch)]
        if self.film is None:
            parts.append(ctx)
        hidden = nn.functional.gelu(self.comp_hidden(torch.cat(parts, dim=1)))
        if self.film is not None:
            gamma, beta = self.film(ctx).chunk(2, dim=1)
            hidden = hidden * (1.0 + gamma) + beta
        composition = self.comp_out(hidden).squeeze(1)
        return base + batch.in_basket * composition

    def view_weights(self) -> dict[str, list[float]] | None:
        """Learned fusion weight of each relational view, per message-passing layer."""
        if not isinstance(self.relation, GraphEncoder):
            return None
        weights = [torch.softmax(layer.gate, 0).tolist() for layer in self.relation.layers]
        return {view: [w[i] for w in weights] for i, view in enumerate(self.cfg.views)}


def mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))


class GraphEncoder(nn.Module):
    """Message passing over several relational views fused by learned softmax gates."""

    def __init__(self, d_in: int, hidden: int, adjacency: Tensor, layers: int) -> None:
        super().__init__()
        self.register_buffer("adjacency", adjacency)
        self.inp = nn.Linear(d_in, hidden)
        self.layers = nn.ModuleList(_MultiView(hidden, adjacency.shape[0]) for _ in range(layers))

    def forward(self, x: Tensor) -> Tensor:
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h, self.adjacency)
        return h


class _MultiView(nn.Module):
    def __init__(self, hidden: int, n_views: int) -> None:
        super().__init__()
        self.own = nn.Linear(hidden, hidden)
        self.views = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(n_views))
        self.gate = nn.Parameter(torch.zeros(n_views))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: Tensor, adjacency: Tensor) -> Tensor:
        gates = torch.softmax(self.gate, 0)
        message = sum(
            g * lin(a @ h) for g, lin, a in zip(gates, self.views, adjacency, strict=True)
        )
        return self.norm(h + nn.functional.gelu(self.own(h) + message))


def _operator(cfg: NetConfig) -> nn.Module:
    if cfg.basket == "none":
        return _NoBasket()
    if cfg.basket == "pool":
        return _Pool(cfg.hidden, cfg.dim)
    if cfg.basket == "attention":
        return _Attention(cfg.hidden, cfg.dim, cfg.attention_layers, cfg.heads)
    return _Interaction(
        cfg.hidden, cfg.similarity_heads, cfg.similarity_dim, cfg.leave_one_out, cfg.risk_weighted
    )


def _pad(values: Tensor, index: Tensor) -> tuple[Tensor, Tensor]:
    mask = index >= 0
    padded = values[index.clamp_min(0)]
    return padded * mask.unsqueeze(-1).to(values.dtype), mask


def _unpad(padded: Tensor, index: Tensor, n: int) -> Tensor:
    mask = index >= 0
    out = padded.new_zeros(n, padded.shape[-1])
    out[index[mask]] = padded[mask]
    return out


class _NoBasket(nn.Module):
    d_out = 0

    def forward(self, x: Tensor, z: Tensor, batch: Batch) -> Tensor:
        return x.new_zeros(x.shape[0], 0)


class _Pool(nn.Module):
    def __init__(self, hidden: int, dim: int) -> None:
        super().__init__()
        self.d_out = dim
        self.phi = mlp(hidden, hidden, dim)
        self.rho = mlp(dim, hidden, dim)

    def forward(self, x: Tensor, z: Tensor, batch: Batch) -> Tensor:
        e, mask = _pad(self.phi(x), batch.index)
        mean = e.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        summary = self.rho(mean).unsqueeze(1).expand(-1, e.shape[1], -1)
        return _unpad(summary, batch.index, x.shape[0])


class _Attention(nn.Module):
    def __init__(self, hidden: int, dim: int, layers: int, heads: int) -> None:
        super().__init__()
        self.d_out = dim
        self.inp = nn.Linear(hidden, dim)
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim_feedforward=2 * dim, dropout=0.0, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, x: Tensor, z: Tensor, batch: Batch) -> Tensor:
        if batch.index.shape[0] == 0:  # a batch of single lines only
            return x.new_zeros(x.shape[0], self.d_out)
        e, mask = _pad(self.inp(x), batch.index)
        with sdpa_kernel(SDPBackend.MATH):  # the fused kernels' backward is non-deterministic
            out = self.encoder(e, src_key_padding_mask=~mask)
        return _unpad(out, batch.index, x.shape[0])


class _Interaction(nn.Module):
    """Learned similarity shares.

    Head ``h`` scores bonds ``i`` and ``j`` with ``k_h(i, j) = sigmoid(<q_h(z_i), k_h(z_j)> /
    sqrt(d))`` on bond embeddings ``z``, and the line reads

        share_h(i) = sum_{j != i} w_j k_h(i, j) / sum_{j != i} w_j
        net_h(i)   = s_i sum_{j != i} w_j s_j k_h(i, j) / sum_{j != i} w_j

    with DV01 weights ``w`` and sides ``s``: the risk-weighted share of the rest of the basket
    that is similar to the line, and its side-netted version.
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
        e, mask = _pad(self.norm(z), batch.index)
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
        return _unpad(features, batch.index, x.shape[0])
