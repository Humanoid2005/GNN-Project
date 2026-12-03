"""YelpChi loading: the .mat file (or yelp.zip containing it) -> a PyTorch Geometric graph with a stratified
train / val / test split given in percent."""
import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from scipy.io import loadmat
from torch_geometric.data import Data

EDGE_TYPES = ("homo", "net_rur", "net_rsr", "net_rtr")


def find_dataset(path):
    """`path` if it is a file; otherwise YelpChi.mat (or a .zip) inside it or next to it. Hosts such as Kaggle unpack
    uploaded archives, so data/yelp.zip may arrive as a folder data/yelp/ holding YelpChi.mat."""
    path = Path(path)
    if path.is_file():
        return path
    for folder in (path, path.with_suffix(""), path.parent):
        if folder.is_dir():
            found = sorted(folder.rglob("YelpChi.mat")) or sorted(folder.rglob("*.zip"))
            if found:
                return found[0]
    raise FileNotFoundError(f"YelpChi dataset not found: {path} (and no YelpChi.mat or .zip in or next to it)")


def read_mat(path):
    """The raw YelpChi dict from YelpChi.mat, or from a .zip that contains it."""
    path = find_dataset(path)
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith("YelpChi.mat"))
            return loadmat(io.BytesIO(archive.read(name)))
    return loadmat(path)


def split_masks(y, train_pct, val_pct, test_pct, seed):
    """Stratified random train / val / test masks: each class is split by the given percentages."""
    if min(train_pct, val_pct, test_pct) <= 0 or abs(train_pct + val_pct + test_pct - 100) > 1e-6:
        raise ValueError(f"split percentages must be positive and sum to 100, got {train_pct}/{val_pct}/{test_pct}")
    generator = torch.Generator().manual_seed(seed)
    train, val, test = (torch.zeros(y.numel(), dtype=torch.bool) for _ in range(3))
    for label in torch.unique(y):
        idx = torch.where(y == label)[0]
        idx = idx[torch.randperm(idx.numel(), generator=generator)]
        n_train = max(1, int(idx.numel() * train_pct / 100))
        n_val = int(idx.numel() * val_pct / 100)
        train[idx[:n_train]] = True
        val[idx[n_train:n_train + n_val]] = True
        test[idx[n_train + n_val:]] = True
    return train, val, test


def load_yelpchi(path, edge_type="net_rur", train_pct=70, val_pct=10, test_pct=20, split_seed=42, standardize=True):
    """YelpChi as a PyG `Data` graph on `edge_type` with train/val/test masks.

    With `standardize`, features are shifted and scaled with the mean / std of the training nodes only, so nothing
    leaks from validation or test. The split is transductive: every node and edge is in the graph, only the
    training labels are used in the loss.
    """
    if edge_type not in EDGE_TYPES:
        raise ValueError(f"unknown edge type {edge_type!r}; choose from {EDGE_TYPES}")
    raw = read_mat(path)
    features = raw["features"].toarray() if hasattr(raw["features"], "toarray") else raw["features"]
    x = torch.as_tensor(features, dtype=torch.float32)
    y = torch.as_tensor(np.asarray(raw["label"]).reshape(-1), dtype=torch.long)
    train_mask, val_mask, test_mask = split_masks(y, train_pct, val_pct, test_pct, split_seed)
    if standardize:
        mean, std = x[train_mask].mean(dim=0), x[train_mask].std(dim=0)
        x = (x - mean) / std.clamp_min(1e-6)
    coo = raw[edge_type].tocoo()
    edge_index = torch.as_tensor(np.stack((coo.row, coo.col)), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)


def describe(data):
    """One-line summary of the graph and its split."""
    parts = [f"{data.num_nodes:,} nodes", f"{data.edge_index.size(1):,} directed edges", f"{data.num_features} features"]
    for name in ("train", "val", "test"):
        mask = data[f"{name}_mask"]
        parts.append(f"{name} {int(mask.sum()):,} ({100 * float(data.y[mask].float().mean()):.2f}% fraud)")
    return " | ".join(parts)
