"""PPRGo (Bojchevski et al., KDD 2020).

An MLP scores every node from its own features. A node's prediction is then the
personalized-PageRank-weighted sum of the MLP outputs of its top-k PPR
neighbours:

    logits_i = sum_{j in topk(i)} pi(i, j) * MLP(x_j)

The PPR neighbourhoods are computed once in `prepare` (Andersen push via
`torch_geometric.utils.get_ppr`), so training costs about as much as an MLP.

model_kwargs:
    alpha     teleport probability (default 0.25); larger = more weight on the node itself
    eps       push-algorithm tolerance (default 1e-4)
    topk      neighbours kept per node (default 32)
    norm      "row" (weights sum to 1, default) | "none"
    weights   "ppr" (default) | "uniform" (same top-k, equal weights) | "self" (MLP only)   (ablation C)
    skip      "none" (default) | "res": identity residuals inside the MLP (see base.check_skip)
    norm_layer "none" (default) | "layer": LayerNorm inside the MLP (named so it does not
              clash with `norm`, the PPR-weight normalisation above)
    batch_size  0 = full batch over training nodes (default); >0 = mini-batches as in the paper

PPR is computed only for labeled nodes, which are the only ones trained or
scored; unlabeled nodes still shape those neighbourhoods. Other nodes fall
back to their own MLP output.
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data

from .base import BaseModel
from .mlp import MLP


def topk_ppr(edge_index: torch.Tensor, num_nodes: int, targets: torch.Tensor, alpha: float, eps: float, k: int):
    """Return padded [num_nodes, k] neighbour indices and PPR weights (zero rows for non-targets)."""
    nbr = torch.arange(num_nodes).unsqueeze(1).repeat(1, k)  # pad with self
    w = torch.zeros(num_nodes, k)
    w[:, 0] = 1.0  # non-targets: self only

    if edge_index.size(1) == 0:
        return nbr, w

    from torch_geometric.utils import get_ppr

    # get_ppr walks row -> col. Messages flow source -> target, so walk the
    # reversed edges: node i's neighbourhood = the nodes that send messages to i.
    ppr_index, ppr_w = get_ppr(edge_index.flip(0), alpha=alpha, eps=eps, target=targets, num_nodes=num_nodes)
    row, col, val = ppr_index[0].numpy(), ppr_index[1].numpy(), ppr_w.numpy()

    order = np.lexsort((-val, row))  # by row, then descending weight
    row, col, val = row[order], col[order], val[order]
    starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    group_start = np.repeat(starts, np.diff(np.r_[starts, len(row)]))
    rank = np.arange(len(row)) - group_start
    keep = rank < k
    row, col, val, rank = row[keep], col[keep], val[keep], rank[keep]

    w[targets] = 0.0
    nbr[torch.from_numpy(row), torch.from_numpy(rank)] = torch.from_numpy(col)
    w[torch.from_numpy(row), torch.from_numpy(rank)] = torch.from_numpy(val).float()
    return nbr, w


class PPRGo(BaseModel):
    needs_prepare = True

    def __init__(self, in_dim: int, hidden: int, num_layers: int, dropout: float, **kw):
        super().__init__()
        self.mlp = MLP(
            in_dim, hidden, 2, num_layers, dropout, skip=kw.get("skip", "none"), norm=kw.get("norm_layer", "none")
        )
        self.alpha = kw.get("alpha", 0.25)
        self.eps = kw.get("eps", 1e-4)
        self.topk = kw.get("topk", 32)
        self.norm = kw.get("norm", "row")
        self.weights = kw.get("weights", "ppr")
        self.batch_size = kw.get("batch_size", 0)

    # -- preprocessing -------------------------------------------------------
    def prepare(self, data: Data, device: torch.device) -> None:
        n = data.num_nodes
        targets = torch.where(data.y >= 0)[0]
        nbr, w = topk_ppr(data.edge_index, n, targets, self.alpha, self.eps, self.topk)

        if self.weights == "uniform":
            w = (w > 0).float()
        elif self.weights == "self":
            nbr = torch.arange(n).unsqueeze(1)
            w = torch.ones(n, 1)
        elif self.weights != "ppr":
            raise ValueError(f"unknown weights option {self.weights!r}")
        if self.norm == "row":
            w = w / w.sum(1, keepdim=True).clamp(min=1e-12)

        self.info = {
            "mean_neighbours": float((w[targets] > 0).sum(1).float().mean()),
            "mean_self_weight": float(w[targets][nbr[targets] == targets.unsqueeze(1)].sum() / len(targets)),
        }
        self.x = data.x.to(device)
        self.nbr = nbr.to(device)
        self.w = w.to(device)
        self.y = data.y.to(device)
        self.train_idx = torch.where(data.train_mask)[0].to(device)
        # full-batch training only needs the MLP on the training nodes' neighbourhoods
        self._train_uniq, self._train_inv = torch.unique(self.nbr[self.train_idx], return_inverse=True)
        self.info["train_neighbourhood_nodes"] = int(self._train_uniq.numel())

    # -- forward ---------------------------------------------------------------
    def _logits(self, idx: torch.Tensor | None, full_h: torch.Tensor | None = None) -> torch.Tensor:
        """Logits for nodes `idx` (None = all nodes)."""
        nbr = self.nbr if idx is None else self.nbr[idx]
        w = self.w if idx is None else self.w[idx]
        if full_h is None:  # mini-batch: run the MLP only on the needed rows
            uniq, inv = torch.unique(nbr, return_inverse=True)
            h = self.mlp(self.x[uniq])[inv]
        else:
            h = full_h[nbr]
        return (w.unsqueeze(-1) * h).sum(1)

    def train_epoch(self, data, optimizer, loss_fn, device) -> float:
        self.train()
        if not self.batch_size:
            optimizer.zero_grad()
            h = self.mlp(self.x[self._train_uniq])[self._train_inv]
            logits = (self.w[self.train_idx].unsqueeze(-1) * h).sum(1)
            loss = loss_fn(logits, self.y[self.train_idx])
            loss.backward()
            optimizer.step()
            return loss.item()

        perm = self.train_idx[torch.randperm(len(self.train_idx), device=self.train_idx.device)]
        total = 0.0
        for batch in perm.split(self.batch_size):
            optimizer.zero_grad()
            loss = loss_fn(self._logits(batch), self.y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        return total / len(perm)

    @torch.no_grad()
    def predict(self, data, device, idx=None) -> torch.Tensor:
        self.eval()
        if idx is not None:
            return self._logits(idx.to(self.x.device)).cpu()
        return self._logits(None, full_h=self.mlp(self.x)).cpu()

    @torch.no_grad()
    def layer_outputs(self) -> list[torch.Tensor]:
        """Per-layer states of PPRGo's MLP (node-wise: the graph only enters after the MLP)."""
        self.eval()
        hs = []
        self.mlp.encode(self.x, collect=hs)
        return hs

    @torch.no_grad()
    def embed(self, data, device) -> torch.Tensor:
        """PPR-weighted aggregate of the MLP's hidden layer (input to the output layer)."""
        self.eval()
        h = self.mlp.encode(self.x)
        out = torch.empty_like(h)
        for chunk in torch.arange(data.num_nodes, device=h.device).split(8192):
            out[chunk] = (self.w[chunk].unsqueeze(-1) * h[self.nbr[chunk]]).sum(1)
        return out.cpu()
