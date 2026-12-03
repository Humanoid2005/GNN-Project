import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import APPNP
from torch_geometric.utils import add_remaining_self_loops, degree, get_ppr, to_dense_batch, to_torch_csr_tensor


def topk_ppr(edge_index, num_nodes, targets, alpha, eps, topk):
    """The top-k PPR neighbours of each (sorted) target and their scores, as [num_targets, k], zero-padded.

    get_ppr gives the random-walk PPR of A + I with the push algorithm; D^1/2 Pi D^-1/2 rescales it to the PPR of
    D^-1/2 (A + I) D^-1/2, the propagation APPNP applies at inference.
    """
    edge_index, _ = add_remaining_self_loops(edge_index.cpu(), num_nodes=num_nodes)
    targets = targets.cpu()
    (row, col), score = get_ppr(edge_index, alpha=alpha, eps=eps, target=targets, num_nodes=num_nodes)

    # Sort by target, then by descending score, so to_dense_batch keeps the k best per target.
    row = torch.searchsorted(targets, row)
    order = score.argsort(descending=True)
    order = order[row[order].argsort(stable=True)]
    neighbors, _ = to_dense_batch(col[order], row[order], max_num_nodes=topk, batch_size=targets.numel())
    scores, _ = to_dense_batch(score[order], row[order], max_num_nodes=topk, batch_size=targets.numel())

    deg = degree(edge_index[0], num_nodes)
    scores = scores * deg[targets].sqrt().unsqueeze(1) / deg[neighbors].sqrt()
    return neighbors, scores.float()


class PPRGo(nn.Module):
    """PPRGo (Bojchevski et al., 2020): z_u = sum_v pi(u, v) MLP(x_v) over the top-k PPR neighbours v of u.

    Training uses the push-approximated top-k PPR of the training nodes (computed once), in mini-batches of
    `batch_size` targets. Inference runs K steps of power iteration z <- (1 - alpha) A z + alpha MLP(x) on the full
    graph (APPNP). The MLP's hidden layers are dropout -> Linear -> norm -> ReLU; `norm` is "batch_norm" or "none".
    With `class_weights` the loss weighs each class by the inverse of its frequency
    among the training nodes.
    """

    def __init__(self, in_channels, out_channels=2, hidden_channels=256, num_layers=3, dropout=0.2, norm="none",
                 alpha=0.1, eps=1e-4, topk=64, K=2, batch_size=512, class_weights=True):
        super().__init__()
        layers, in_dim = [], in_channels
        for _ in range(num_layers - 1):
            layers.extend([nn.Dropout(dropout), nn.Linear(in_dim, hidden_channels)])
            if norm == "batch_norm":
                layers.append(nn.BatchNorm1d(hidden_channels))
            layers.append(nn.ReLU())
            in_dim = hidden_channels
        layers.extend([nn.Dropout(dropout), nn.Linear(in_dim, out_channels)])
        self.mlp = nn.Sequential(*layers)
        self.propagate = APPNP(K, alpha, cached=True)
        self.alpha, self.eps, self.topk = alpha, eps, topk
        self.batch_size, self.class_weights = batch_size, class_weights
        self._data = self._adj_data = None

    def forward(self, x, neighbors, weights):
        """sum_k weights[u, k] MLP(x[neighbors[u, k]]) for every row u, running the MLP once per distinct node."""
        nodes, index = neighbors.unique(return_inverse=True)
        return (weights.unsqueeze(-1) * self.mlp(x[nodes])[index]).sum(dim=1)

    def fit(self, data, optimizer):
        """One epoch over the training nodes; returns the mean training loss."""
        self._prepare(data)
        self.train()
        n = self.train_idx.numel()
        losses = []
        for batch in torch.randperm(n, device=data.x.device).split(self.batch_size):
            out = self(data.x, self.neighbors[batch], self.weights[batch])
            loss = F.cross_entropy(out, data.y[self.train_idx[batch]], weight=self.loss_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return sum(losses) / len(losses)

    @torch.no_grad()
    def predict(self, data):
        """Logits for every node: the MLP output propagated with APPNP on the full graph."""
        self.eval()
        if self._adj_data is not data:
            self._adj_t = to_torch_csr_tensor(data.edge_index.flip(0), size=(data.num_nodes, data.num_nodes))
            self._adj_data = data
        return self.propagate(self.mlp(data.x), self._adj_t)

    def _prepare(self, data):
        """Top-k PPR neighbours of the training nodes, once per graph."""
        if self._data is data:
            return
        self.train_idx = data.train_mask.nonzero().view(-1)
        neighbors, weights = topk_ppr(data.edge_index, data.num_nodes, self.train_idx, self.alpha, self.eps, self.topk)
        self.neighbors, self.weights = neighbors.to(data.x.device), weights.to(data.x.device)
        counts = data.y[self.train_idx].bincount().float()
        self.loss_weight = counts.sum() / (counts.numel() * counts) if self.class_weights else None
        self._data = data
