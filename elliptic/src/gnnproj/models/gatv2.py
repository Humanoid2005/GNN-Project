"""GATv2 (Brody et al., ICLR 2022) with GraphSAGE's neighbour sampler and exact inference.

model_kwargs (plus GraphSAGE's fanout / batch_size / skip / norm):
    heads          attention heads in hidden layers (default 4; must divide hidden)
    residual       learned linear skip of the node's own features (default True)
    attn_dropout   dropout on attention coefficients (default 0.0)
"""

from __future__ import annotations

from torch import nn
from torch_geometric.nn import GATv2Conv

from .graphsage import GraphSAGE


class GATv2(GraphSAGE):
    def _build_convs(self, dims: list[int], kw: dict) -> nn.ModuleList:
        heads = kw.get("heads", 4)
        residual = kw.get("residual", True)
        attn_dropout = kw.get("attn_dropout", 0.0)
        convs = []
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            last = i == len(dims) - 2
            if last:
                convs.append(GATv2Conv(a, b, heads=1, concat=False, residual=residual, dropout=attn_dropout))
            else:
                if b % heads:
                    raise ValueError(f"hidden={b} must be divisible by heads={heads}")
                convs.append(
                    GATv2Conv(a, b // heads, heads=heads, concat=True, residual=residual, dropout=attn_dropout)
                )
        return nn.ModuleList(convs)
