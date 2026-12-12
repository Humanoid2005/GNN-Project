"""Feature-only MLP baseline: the reference point for 'does the graph help?' (A1)."""

from __future__ import annotations

import torch
from torch import nn

from .base import BaseModel, check_skip, make_norms


class MLP(BaseModel):
    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int = 2,
        num_layers: int = 2,
        dropout: float = 0.3,
        skip: str = "none",
        norm: str = "none",
    ):
        super().__init__()
        self.skip = check_skip(skip)
        dims = [in_dim] + [hidden] * (num_layers - 1)
        self.hidden_layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.norms = make_norms(norm, hidden, len(self.hidden_layers))
        self.out = nn.Linear(dims[-1], out_dim)
        self.dropout = nn.Dropout(dropout)

    def encode(self, x: torch.Tensor, collect: list | None = None) -> torch.Tensor:
        if collect is not None:
            collect.append(x)
        for i, (layer, norm) in enumerate(zip(self.hidden_layers, self.norms)):
            h = self.dropout(torch.relu(norm(layer(x))))
            x = x + h if (self.skip == "res" and i > 0) else h
            if collect is not None:
                collect.append(x)
        return x

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor | None = None) -> torch.Tensor:
        return self.out(self.encode(x))

    def train_epoch(self, data, optimizer, loss_fn, device) -> float:
        # an MLP needs no neighbours: only the training rows are touched
        self.train()
        d = self._data_on_device
        optimizer.zero_grad()
        loss = loss_fn(self(d.x[d.train_mask]), d.y[d.train_mask])
        loss.backward()
        optimizer.step()
        return loss.item()

    @torch.no_grad()
    def predict(self, data, device, idx=None):
        self.eval()
        x = self._data_on_device.x
        return self(x if idx is None else x[idx.to(x.device)]).cpu()

    @torch.no_grad()
    def layer_outputs(self) -> list[torch.Tensor]:
        self.eval()
        hs = []
        self.encode(self._data_on_device.x, collect=hs)
        return hs

    @torch.no_grad()
    def embed(self, data, device):
        self.eval()
        return self.encode(self._data_on_device.x).cpu()
