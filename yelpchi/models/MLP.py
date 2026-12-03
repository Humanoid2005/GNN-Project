import torch
import torch.nn.functional as F
from torch import nn


class MLP(nn.Module):
    """Graph-free baseline: a plain MLP on each review's own 32 features; the edges are never used.

    Hidden layers are Linear -> norm -> ReLU -> dropout; `norm` is "batch_norm" or "none". Training runs over the
    training nodes in mini-batches of `batch_size`. With `class_weights` the loss weighs each class by the inverse of
    its frequency among the training nodes.
    """

    def __init__(self, in_channels, out_channels=2, hidden_channels=256, num_layers=3, dropout=0.2,
                 norm="batch_norm", batch_size=512, class_weights=True):
        super().__init__()
        layers, in_dim = [], in_channels
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_channels))
            if norm == "batch_norm":
                layers.append(nn.BatchNorm1d(hidden_channels))
            layers.extend([nn.ReLU(), nn.Dropout(dropout)])
            in_dim = hidden_channels
        layers.append(nn.Linear(in_dim, out_channels))
        self.mlp = nn.Sequential(*layers)
        self.batch_size, self.class_weights = batch_size, class_weights

    def forward(self, x):
        return self.mlp(x)

    def fit(self, data, optimizer):
        """One epoch over the training nodes; returns the mean training loss."""
        self.train()
        train_idx = data.train_mask.nonzero().view(-1)
        counts = data.y[train_idx].bincount().float()
        weight = counts.sum() / (counts.numel() * counts) if self.class_weights else None
        losses = []
        for batch in train_idx[torch.randperm(train_idx.numel(), device=train_idx.device)].split(self.batch_size):
            loss = F.cross_entropy(self(data.x[batch]), data.y[batch], weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return sum(losses) / len(losses)

    @torch.no_grad()
    def predict(self, data):
        """Logits for every node."""
        self.eval()
        return self(data.x)
