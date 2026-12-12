"""Common interface every model implements, so the trainer stays model-agnostic.

Defaults implement full-batch training with `forward(x, edge_index)`. Models
that need mini-batching (GraphSAGE neighbour sampling, Cluster-GCN partitions,
PPRGo top-k PPR neighbourhoods) override `prepare`, `train_epoch` and/or
`predict`.
"""

from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data


class BaseModel(nn.Module):
    #: whether `prepare` does real precomputation worth timing separately
    needs_prepare = False

    def prepare(self, data: Data, device: torch.device) -> None:
        """One-off preprocessing (loaders, partitions, PPR). Timed as `prepare_time_s`."""
        # NB: Data.to() is in-place in PyG, so build a separate device copy and
        # leave the caller's (CPU) graph untouched.
        self._data_on_device = Data(
            x=data.x.to(device),
            edge_index=data.edge_index.to(device),
            y=data.y.to(device),
            train_mask=data.train_mask.to(device),
            num_nodes=data.num_nodes,
        )

    def train_epoch(self, data: Data, optimizer, loss_fn, device: torch.device) -> float:
        self.train()
        d = self._data_on_device
        optimizer.zero_grad()
        out = self(d.x, d.edge_index)
        loss = loss_fn(out[d.train_mask], d.y[d.train_mask])
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def predict(self, data: Data, device: torch.device, idx: torch.Tensor | None = None) -> torch.Tensor:
        """Logits [num_nodes, 2] for every node (or [len(idx), 2] for nodes `idx`), on CPU.

        Models that can score a subset without touching the whole graph (MLP,
        PPRGo) override this so per-epoch validation only costs the val nodes."""
        self.eval()
        d = self._data_on_device
        out = self(d.x, d.edge_index)
        return (out if idx is None else out[idx.to(out.device)]).cpu()

    @torch.no_grad()
    def embed(self, data: Data, device: torch.device) -> torch.Tensor | None:
        """Optional penultimate-layer embeddings (for t-SNE). Override if supported."""
        return None


SKIP_OPTIONS = ("none", "res")


def check_skip(skip: str) -> str:
    """ "none" | "res": identity residual around each hidden -> hidden layer.
    With 2 layers there is no such layer, so "res" equals "none"."""
    if skip not in SKIP_OPTIONS:
        raise ValueError(f"unknown skip {skip!r}; use one of {SKIP_OPTIONS}")
    return skip


NORM_OPTIONS = ("none", "layer")


def make_norms(norm: str, dim: int, count: int) -> nn.ModuleList:
    """ "none" | "layer": LayerNorm after every hidden layer (layer -> norm -> ReLU).
    Per-node, so it does not depend on batch composition or carry statistics to test steps."""
    if norm not in NORM_OPTIONS:
        raise ValueError(f"unknown norm {norm!r}; use one of {NORM_OPTIONS}")
    make = (lambda: nn.LayerNorm(dim)) if norm == "layer" else nn.Identity
    return nn.ModuleList(make() for _ in range(count))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
