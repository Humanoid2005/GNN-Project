"""GraphSAGE (Hamilton et al., NeurIPS 2017) with uniform neighbour sampling.

Training: mini-batches of labelled training nodes. For each batch, a fixed number
of neighbours is sampled per node and per hop (with replacement, as in the paper),
and the GNN runs on the sampled subgraph only. The loss uses the batch nodes.

Inference is exact: all neighbours, on the k-hop subgraph around the nodes being
scored (no sampling noise in validation/test numbers).

The sampler is implemented here (vectorised over a CSR of incoming edges) instead of
PyG's NeighborLoader, which needs pyg-lib or torch-sparse; neither is installed on Kaggle.

model_kwargs:
    fanout        neighbours sampled per hop, e.g. [25, 10] (default, the paper's S1, S2).
                  Hop i uses fanout[i] (the last value repeats for deeper models).
                  [] = no sampling: full-batch training on the whole graph.
    batch_size    training nodes per step (default 1024)
    aggr          "mean" (default) | "max" | "sum"                       (ablation C)
    skip          "none" (default) | "res": identity residuals between hidden layers (base.check_skip)
    norm          "none" (default) | "layer": LayerNorm after each hidden layer (base.make_norms)
    root_weight   separate weight for the node's own features (default True; False = ablation C)
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import k_hop_subgraph

from .base import BaseModel, check_skip, make_norms


class GraphSAGE(BaseModel):
    needs_prepare = True

    def __init__(self, in_dim: int, hidden: int, num_layers: int, dropout: float, **kw):
        super().__init__()
        self.fanout = list(kw.get("fanout", [25, 10]))
        self.batch_size = kw.get("batch_size", 1024)
        self.num_layers = num_layers
        self.skip = check_skip(kw.get("skip", "none"))
        dims = [in_dim] + [hidden] * (num_layers - 1) + [2]
        self.convs = self._build_convs(dims, kw)
        self.norms = make_norms(kw.get("norm", "none"), hidden, len(self.convs) - 1)
        self.dropout = nn.Dropout(dropout)

    def _build_convs(self, dims: list[int], kw: dict) -> nn.ModuleList:
        aggr = kw.get("aggr", "mean")
        root_weight = kw.get("root_weight", True)
        return nn.ModuleList(SAGEConv(a, b, aggr=aggr, root_weight=root_weight) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x, edge_index, return_hidden: bool = False, collect: list | None = None):
        last = len(self.convs) - 1
        if collect is not None:
            collect.append(x)
        for i, conv in enumerate(self.convs):
            h = self.dropout(x)
            if i == last and return_hidden:
                return h
            h = conv(h, edge_index)
            if i < last:
                h = torch.relu(self.norms[i](h))
            # identity residual around hidden -> hidden layers only
            x = x + h if (self.skip == "res" and 0 < i < last) else h
            if collect is not None and i < last:
                collect.append(x)
        return x

    # -- preprocessing -------------------------------------------------------
    def prepare(self, data: Data, device: torch.device) -> None:
        n = data.num_nodes
        src, dst = data.edge_index
        # CSR over incoming edges: neighbours of i are the sources of edges j -> i,
        # matching the direction SAGEConv aggregates in.
        order = torch.argsort(dst, stable=True)
        self.col = src[order]
        self.deg = torch.bincount(dst, minlength=n)
        self.rowptr = torch.zeros(n + 1, dtype=torch.long)
        self.rowptr[1:] = torch.cumsum(self.deg, 0)

        self.n = n
        self.edge_index_cpu = data.edge_index
        self.train_idx = torch.where(data.train_mask)[0]
        self.x = data.x.to(device)
        self.y = data.y.to(device)
        self.edge_index = data.edge_index.to(device)
        self._visited = torch.zeros(n, dtype=torch.bool)
        self._local = torch.full((n,), -1, dtype=torch.long)
        self.info = {
            "fanout": self.fanout,
            "batch_size": self.batch_size,
            "mean_in_degree": float(self.deg.float().mean()),
            "zero_in_degree_frac": float((self.deg == 0).float().mean()),
        }

    def _fanout(self, hop: int) -> int:
        return self.fanout[min(hop, len(self.fanout) - 1)]

    def _sample(self, seeds: torch.Tensor):
        """Sampled subgraph around `seeds`. Returns (nodes, edge_index local); seeds come first."""
        visited, local = self._visited, self._local
        visited[seeds] = True
        node_parts, src_parts, dst_parts = [seeds], [], []
        frontier = seeds
        for hop in range(self.num_layers):
            deg = self.deg[frontier]
            f, d = frontier[deg > 0], deg[deg > 0]
            if len(f) == 0:
                break
            k = self._fanout(hop)
            tgt = f.repeat_interleave(k)
            offset = (torch.rand(len(tgt)) * d.repeat_interleave(k)).long()
            nbr = self.col[self.rowptr[tgt] + offset]
            src_parts.append(nbr)
            dst_parts.append(tgt)
            new = nbr.unique()
            new = new[~visited[new]]
            visited[new] = True
            node_parts.append(new)
            frontier = new
        nodes = torch.cat(node_parts)
        visited[nodes] = False  # reset scratch buffers for the next batch
        local[nodes] = torch.arange(len(nodes))
        if src_parts:
            ei = torch.stack([local[torch.cat(src_parts)], local[torch.cat(dst_parts)]])
        else:
            ei = torch.empty(2, 0, dtype=torch.long)
        local[nodes] = -1
        return nodes, ei

    # -- training ------------------------------------------------------------
    def train_epoch(self, data, optimizer, loss_fn, device) -> float:
        self.train()
        if not self.fanout:  # full-batch
            optimizer.zero_grad()
            out = self(self.x, self.edge_index)
            idx = self.train_idx.to(out.device)
            loss = loss_fn(out[idx], self.y[idx])
            loss.backward()
            optimizer.step()
            return loss.item()

        perm = self.train_idx[torch.randperm(len(self.train_idx))]
        total, count = 0.0, 0
        for seeds in perm.split(self.batch_size):
            nodes, ei = self._sample(seeds)
            nodes_d = nodes.to(self.x.device)
            optimizer.zero_grad()
            out = self(self.x[nodes_d], ei.to(self.x.device))[: len(seeds)]
            loss = loss_fn(out, self.y[nodes_d[: len(seeds)]])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(seeds)
            count += len(seeds)
        return total / max(count, 1)

    # -- inference -----------------------------------------------------------
    @torch.no_grad()
    def predict(self, data, device, idx=None) -> torch.Tensor:
        self.eval()
        if idx is None:
            return self(self.x, self.edge_index).cpu()
        # exact: all neighbours, restricted to the num_layers-hop receptive field of idx
        subset, ei, mapping, _ = k_hop_subgraph(
            idx, self.num_layers, self.edge_index_cpu, relabel_nodes=True, num_nodes=self.n
        )
        out = self(self.x[subset.to(self.x.device)], ei.to(self.x.device))
        return out[mapping.to(out.device)].cpu()

    @torch.no_grad()
    def layer_outputs(self) -> list[torch.Tensor]:
        """[input, after hidden layer 1, ..., after hidden layer L-1] on the full graph."""
        self.eval()
        hs = []
        self(self.x, self.edge_index, collect=hs)
        return hs

    @torch.no_grad()
    def embed(self, data, device) -> torch.Tensor:
        """Input to the last convolution (the penultimate representation)."""
        self.eval()
        return self(self.x, self.edge_index, return_hidden=True).cpu()
