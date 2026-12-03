import copy

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import NeighborLoader
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import trim_to_layer


class GraphSAGE(nn.Module):
    """GraphSAGE (Hamilton et al., 2017): SAGEConv layers h_v' = W_self h_v + W_neigh AGG({h_u : u in S(v)}).

    Hidden layers are conv -> norm -> ReLU -> (+ residual skip) -> dropout; dropout is also applied to the input.
    Training batches come from NeighborLoader: `batch_size` training nodes with `num_neighbours` sampled neighbours
    per hop (-1 = all). Inference is exact and layer-wise over all neighbours, `eval_batch_size` nodes at a time.
    `aggr` is "mean", "max" or "sum"; `norm` is "batch_norm" or "none". With `class_weights` the loss weighs each
    class by the inverse of its frequency among the training nodes.
    """

    def __init__(self, in_channels, out_channels=2, hidden_channels=256, num_layers=3, dropout=0.2, aggr="mean",
                 norm="batch_norm", skip_connections=True, num_neighbours=(25, 10, 10), batch_size=512,
                 eval_batch_size=2048, class_weights=True):
        super().__init__()
        if len(num_neighbours) != num_layers:
            raise ValueError(f"need one num_neighbours entry per layer, got {len(num_neighbours)} for {num_layers}")
        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.convs = nn.ModuleList(SAGEConv(i, o, aggr=aggr) for i, o in zip(dims[:-1], dims[1:]))
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_channels) if norm == "batch_norm" else nn.Identity()
                                   for _ in range(num_layers - 1))
        self.dropout = nn.Dropout(dropout)
        # Residual skip connections on the hidden layers (the first one projects the input to hidden_channels).
        self.skip_connections = skip_connections
        self.input_skip = (nn.Linear(in_channels, hidden_channels, bias=False)
                           if num_layers > 1 and in_channels != hidden_channels else nn.Identity())
        self.num_neighbours = list(num_neighbours)
        self.batch_size, self.eval_batch_size = batch_size, eval_batch_size
        self.class_weights = class_weights
        self._data = None

    def _hidden(self, i, x, x_in):
        """Everything after the conv of hidden layer i: norm, ReLU and the residual skip."""
        x = F.relu(self.norms[i](x))
        if self.skip_connections:
            x = x + (self.input_skip(x_in) if i == 0 else x_in)
        return x

    def forward(self, x, edge_index, num_sampled_nodes=None, num_sampled_edges=None):
        """Logits for the nodes of `x`. With the per-hop counts of a NeighborLoader batch, every layer drops the
        nodes and edges that can no longer reach the batch's target nodes, so deeper layers run on less."""
        x = self.dropout(x)
        for i, conv in enumerate(self.convs):
            if num_sampled_nodes is not None:
                x, edge_index, _ = trim_to_layer(i, num_sampled_nodes, num_sampled_edges, x, edge_index)
            x_in = x
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = self.dropout(self._hidden(i, x, x_in))
        return x

    def fit(self, data, optimizer):
        """One epoch over the training nodes; returns the mean training loss."""
        self._prepare(data)
        self.train()
        losses = []
        for batch in self.train_loader:
            batch = batch.to(data.x.device, non_blocking=True)
            out = self(batch.x, batch.edge_index, batch.num_sampled_nodes, batch.num_sampled_edges)[: batch.batch_size]
            loss = F.cross_entropy(out, batch.y[: batch.batch_size], weight=self.loss_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return sum(losses) / len(losses)

    @torch.no_grad()
    def predict(self, data):
        """Logits for every node: exact layer-wise inference over all neighbours."""
        self._prepare(data)
        self.eval()
        x_all = data.x
        for i, conv in enumerate(self.convs):
            # The batches visit the nodes in order, each batch's seed nodes first.
            x = torch.cat([conv(x_all[n_id], edge_index)[:size] for n_id, edge_index, size in self._eval_batches])
            if i < len(self.convs) - 1:
                x = self._hidden(i, x, x_all)
            x_all = x
        return x_all

    def _prepare(self, data):
        """Neighbour loaders for sampled training and the (deterministic, cached) 1-hop inference batches."""
        if self._data is data:
            return
        graph = copy.copy(data).cpu()   # the loaders sample on the CPU
        pin = data.x.is_cuda
        self.train_loader = NeighborLoader(graph, num_neighbors=self.num_neighbours, batch_size=self.batch_size,
                                           input_nodes=graph.train_mask, shuffle=True, pin_memory=pin)
        eval_loader = NeighborLoader(graph, num_neighbors=[-1], batch_size=self.eval_batch_size, pin_memory=pin)
        device = data.x.device
        self._eval_batches = [(b.n_id.to(device), b.edge_index.to(device), b.batch_size) for b in eval_loader]
        counts = data.y[data.train_mask].bincount().float()
        self.loss_weight = counts.sum() / (counts.numel() * counts) if self.class_weights else None
        self._data = data
