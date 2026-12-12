"""Cluster-GCN (Chiang et al., KDD 2019).

Nodes are split into clusters. Each training step takes a few clusters, builds
the subgraph they induce (keeping edges between the chosen clusters, the
paper's "stochastic multiple partitions"), and runs a GCN on that subgraph
only. Memory is bounded by the batch, and every epoch makes several updates.

On Elliptic the timesteps are a natural partition: no edge crosses timesteps,
so clustering by timestep drops no edges at all. Random partitioning (drops
most edges inside a batch) is provided as an ablation.

model_kwargs:
    partition            "timestep" (default) | "random"
    num_parts            clusters for random partitioning (default 49)
    clusters_per_batch   clusters combined per step (default 2)
    skip                 "none" (default) | "res": identity residuals between hidden layers
    norm                 "none" (default) | "layer": LayerNorm after each hidden layer
    diag_lambda          diagonal enhancement lambda (default 1.0)
    conv                 "clustergcn" (default: (A_hat + lambda diag) X W1 + X W2)
                         | "gcn" (plain GCNConv, no separate self weight)        (ablation C)

Inference runs on whole timesteps (exact, since timesteps are disconnected) or
on the full graph for random partitions.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import ClusterGCNConv, GCNConv
from torch_geometric.utils import subgraph

from .base import BaseModel, check_skip, make_norms


class ClusterGCN(BaseModel):
    needs_prepare = True

    def __init__(self, in_dim: int, hidden: int, num_layers: int, dropout: float, **kw):
        super().__init__()
        self.partition = kw.get("partition", "timestep")
        self.num_parts = kw.get("num_parts", 49)
        self.clusters_per_batch = kw.get("clusters_per_batch", 2)
        diag_lambda = kw.get("diag_lambda", 1.0)
        self.skip = check_skip(kw.get("skip", "none"))
        conv = kw.get("conv", "clustergcn")

        dims = [in_dim] + [hidden] * (num_layers - 1) + [2]
        if conv == "clustergcn":
            make = lambda a, b: ClusterGCNConv(a, b, diag_lambda=diag_lambda)
        elif conv == "gcn":
            make = lambda a, b: GCNConv(a, b)
        else:
            raise ValueError(f"unknown conv {conv!r}")
        self.convs = nn.ModuleList(make(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.norms = make_norms(kw.get("norm", "none"), hidden, len(self.convs) - 1)
        self.dropout = nn.Dropout(dropout)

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
        if self.partition == "timestep":
            cluster = data.timestep - data.timestep.min()
        elif self.partition == "random":
            g = torch.Generator().manual_seed(torch.initial_seed() % 2**31)
            cluster = torch.randint(0, self.num_parts, (n,), generator=g)
        else:
            raise ValueError(f"unknown partition {self.partition!r}")
        self.cluster = cluster
        self.members = [torch.where(cluster == c)[0] for c in range(int(cluster.max()) + 1)]
        # only clusters that contain training labels produce a loss
        has_train = torch.zeros(len(self.members), dtype=torch.bool)
        has_train[cluster[data.train_mask].unique()] = True
        self.train_clusters = torch.where(has_train)[0]

        self.x = data.x.to(device)
        self.y = data.y.to(device)
        self.train_mask = data.train_mask.to(device)
        self.edge_index_cpu = data.edge_index
        self.edge_index = data.edge_index.to(device)
        self.n = n
        self.info = {
            "num_clusters": len(self.members),
            "train_clusters": len(self.train_clusters),
            "edges_kept_in_batch_frac": self._edges_kept_fraction(),
        }

    def _edges_kept_fraction(self) -> float:
        """Share of edges that fall inside a single cluster (what a 1-cluster batch would keep)."""
        if self.edge_index_cpu.size(1) == 0:
            return 1.0
        src, dst = self.edge_index_cpu
        return float((self.cluster[src] == self.cluster[dst]).float().mean())

    def _batch(self, clusters: torch.Tensor):
        nodes = torch.cat([self.members[int(c)] for c in clusters]).sort().values
        ei, _ = subgraph(nodes, self.edge_index_cpu, relabel_nodes=True, num_nodes=self.n)
        return nodes.to(self.x.device), ei.to(self.x.device)

    # -- training ------------------------------------------------------------
    def train_epoch(self, data, optimizer, loss_fn, device) -> float:
        self.train()
        order = self.train_clusters[torch.randperm(len(self.train_clusters))]
        total, count = 0.0, 0
        for batch in order.split(self.clusters_per_batch):
            nodes, ei = self._batch(batch)
            mask = self.train_mask[nodes]
            if not mask.any():
                continue
            optimizer.zero_grad()
            out = self(self.x[nodes], ei)
            loss = loss_fn(out[mask], self.y[nodes][mask])
            loss.backward()
            optimizer.step()
            total += loss.item() * int(mask.sum())
            count += int(mask.sum())
        return total / max(count, 1)

    # -- inference -----------------------------------------------------------
    @torch.no_grad()
    def _full(self, return_hidden=False):
        return self(self.x, self.edge_index, return_hidden=return_hidden)

    @torch.no_grad()
    def predict(self, data, device, idx=None) -> torch.Tensor:
        self.eval()
        if idx is None or self.partition != "timestep":
            out = self._full()
            return (out if idx is None else out[idx.to(out.device)]).cpu()
        # exact and cheap: run only on the timesteps that contain idx
        clusters = self.cluster[idx].unique()
        nodes, ei = self._batch(clusters)
        out = self(self.x[nodes], ei)
        pos = torch.searchsorted(nodes, idx.to(nodes.device))
        return out[pos].cpu()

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
        return self._full(return_hidden=True).cpu()
