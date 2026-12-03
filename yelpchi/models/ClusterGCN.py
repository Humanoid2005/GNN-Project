import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import ClusterData, ClusterLoader
from torch_geometric.nn import ClusterGCNConv
from torch_geometric.utils import to_torch_csr_tensor


class ClusterGCN(nn.Module):
    """Cluster-GCN (Chiang et al., 2019): a ClusterGCNConv network trained on METIS clusters.

    The graph is partitioned once into `num_parts` clusters. Each training step uses the subgraph induced by
    `clusters_per_batch` random clusters, keeping the edges between them. Inference runs on the full graph through
    a sparse adjacency. Hidden layers are conv -> norm -> ReLU -> (+ residual skip); dropout is applied to every
    layer's input. `norm` is "batch_norm" or "none". With `class_weights` the loss
    weighs each class by the inverse of its frequency among the training nodes.
    """

    def __init__(self, in_channels, out_channels=2, hidden_channels=256, num_layers=3, dropout=0.3,
                 norm="batch_norm", skip_connections=True, num_parts=50, clusters_per_batch=5, diag_lambda=0.0,
                 class_weights=True):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.convs = nn.ModuleList(ClusterGCNConv(i, o, diag_lambda=diag_lambda) for i, o in zip(dims[:-1], dims[1:]))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_channels) if norm == "batch_norm" else nn.Identity()
                                   for _ in range(num_layers - 1))
        self.skip_connections = skip_connections
        self.input_skip = (nn.Linear(in_channels, hidden_channels, bias=False)
                           if num_layers > 1 and in_channels != hidden_channels else nn.Identity())
        self.num_parts, self.clusters_per_batch = num_parts, clusters_per_batch
        self.class_weights = class_weights
        self._data = None

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x_in = x
            x = conv(self.dropout(x), edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(self.norms[i](x))
                if self.skip_connections:
                    x = x + (self.input_skip(x_in) if i == 0 else x_in)
        return x

    def fit(self, data, optimizer):
        """One epoch: one step per group of clusters that contains training nodes; returns the mean loss."""
        self._prepare(data)
        self.train()
        if self.train_loader is None:   # METIS runs once, on the first epoch
            clusters = ClusterData(copy.copy(data).cpu(), num_parts=self.num_parts, log=False)
            self.train_loader = ClusterLoader(clusters, batch_size=self.clusters_per_batch, shuffle=True,
                                              pin_memory=data.x.is_cuda)
        losses = []
        for batch in self.train_loader:
            batch = batch.to(data.x.device, non_blocking=True)
            if not batch.train_mask.any():
                continue
            out = self(batch.x, batch.edge_index)[batch.train_mask]
            loss = F.cross_entropy(out, batch.y[batch.train_mask], weight=self.loss_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return sum(losses) / max(1, len(losses))

    @torch.no_grad()
    def predict(self, data):
        """Logits for every node, on the full graph."""
        self._prepare(data)
        self.eval()
        return self(data.x, self.adj_t)

    def _prepare(self, data):
        """The full sparse adjacency and class weights, once per graph."""
        if self._data is data:
            return
        self.train_loader = None
        # Transposed adjacency (row i holds the in-neighbours of node i), as PyG's sparse convs expect.
        self.adj_t = to_torch_csr_tensor(data.edge_index.flip(0), size=(data.num_nodes, data.num_nodes))
        counts = data.y[data.train_mask].bincount().float()
        self.loss_weight = counts.sum() / (counts.numel() * counts) if self.class_weights else None
        self._data = data
