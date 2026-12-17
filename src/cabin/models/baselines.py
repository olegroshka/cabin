"""The neural baselines: other ways for a line to see its basket, and message passing as
another way to use relations.

A basket reader maps the line representations ``x`` and bond representations ``z`` of a batch
to ``d_out`` features per line. CABIN's own reader is
:class:`cabin.models.cabin.SimilarityShares`; the alternatives are

* :class:`NoBasket`, nothing (the neural floor);
* :class:`DeepSets`, one mean-pooled basket embedding, the same for every line
  (Zaheer et al., 2017);
* :class:`SetTransformer`, self-attention among the lines of a basket (Lee et al., 2019).

:class:`MessagePassing` takes the place of the JEPA embedding in CABIN's relational branch:
message passing over several relation graphs, fused by learned softmax gates
(Gilmer et al., 2017).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from cabin.models.layers import Batch, mlp, pad, unpad


class NoBasket(nn.Module):
    d_out = 0

    def forward(self, x: Tensor, z: Tensor, batch: Batch) -> Tensor:
        return x.new_zeros(x.shape[0], 0)


class DeepSets(nn.Module):
    def __init__(self, hidden: int, dim: int) -> None:
        super().__init__()
        self.d_out = dim
        self.phi = mlp(hidden, hidden, dim)
        self.rho = mlp(dim, hidden, dim)

    def forward(self, x: Tensor, z: Tensor, batch: Batch) -> Tensor:
        e, mask = pad(self.phi(x), batch.index)
        mean = e.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        summary = self.rho(mean).unsqueeze(1).expand(-1, e.shape[1], -1)
        return unpad(summary, batch.index, x.shape[0])


class SetTransformer(nn.Module):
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
        e, mask = pad(self.inp(x), batch.index)
        with sdpa_kernel(SDPBackend.MATH):  # the fused kernels' backward is non-deterministic
            out = self.encoder(e, src_key_padding_mask=~mask)
        return unpad(out, batch.index, x.shape[0])


class MessagePassing(nn.Module):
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

    def view_weights(self) -> list[list[float]]:
        """Fusion weight of each view, per layer."""
        return [torch.softmax(layer.gate, 0).tolist() for layer in self.layers]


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
