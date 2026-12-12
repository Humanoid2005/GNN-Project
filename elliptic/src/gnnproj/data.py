"""Dataset loading and the graph/feature ablation switches.

Loading is split in two steps:
  1. `load_base(dataset)`: parse the raw files once (cached on disk and in memory).
  2. `build_graph(base, cfg)`: apply the config (feature set, edge direction,
     ablations, temporal split, standardisation) and return a PyG `Data`.

Only Elliptic is implemented so far; new datasets register a loader in
`LOADERS` that returns the same `base` dict layout.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, degree, remove_self_loops, to_undirected

from .config import Config

SEARCH_ROOTS = ["/kaggle/input", "data", os.path.expanduser("~/data")]
CACHE_DIR = os.environ.get(
    "GNNPROJ_CACHE",
    "/tmp/gnnproj_cache" if os.path.isdir("/kaggle") else os.path.expanduser("~/.cache/gnnproj"),
)


def _find(filename: str, data_root: str = "") -> str:
    roots = [data_root] if data_root else SEARCH_ROOTS
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            if filename in files:
                return os.path.join(dirpath, filename)
    raise FileNotFoundError(f"{filename} not found under {roots}")


# ---------------------------------------------------------------------------
# Elliptic
# ---------------------------------------------------------------------------
# elliptic_txs_features.csv (no header): txId, timestep, 93 local feats, 72 aggregated feats.
# Weber et al. count the timestep as one of the 94 "local" features.
ELLIPTIC_N_LOCAL = 93  # local features excluding the timestep column
ELLIPTIC_N_AGG = 72


def _load_elliptic(data_root: str = "") -> dict:
    import pandas as pd

    f_feat = _find("elliptic_txs_features.csv", data_root)
    f_edge = _find("elliptic_txs_edgelist.csv", data_root)
    f_cls = _find("elliptic_txs_classes.csv", data_root)

    dtypes = {0: np.int64, 1: np.int64}
    dtypes.update({i: np.float32 for i in range(2, 2 + ELLIPTIC_N_LOCAL + ELLIPTIC_N_AGG)})
    feats = pd.read_csv(f_feat, header=None, dtype=dtypes)
    tx_ids = feats[0].to_numpy()
    timestep = feats[1].to_numpy()
    x = feats.iloc[:, 2:].to_numpy(dtype=np.float32)
    del feats

    index = pd.Series(np.arange(len(tx_ids)), index=tx_ids)

    edges = pd.read_csv(f_edge)
    src = index.loc[edges["txId1"].to_numpy()].to_numpy()
    dst = index.loc[edges["txId2"].to_numpy()].to_numpy()

    classes = pd.read_csv(f_cls)
    cls = classes.set_index("txId").loc[tx_ids, "class"].astype(str).to_numpy()
    # 1 = illicit (positive class), 0 = licit, -1 = unknown
    y = np.full(len(tx_ids), -1, dtype=np.int64)
    y[cls == "1"] = 1
    y[cls == "2"] = 0

    return {
        "name": "elliptic",
        "x_local": torch.from_numpy(x[:, :ELLIPTIC_N_LOCAL].copy()),
        "x_agg": torch.from_numpy(x[:, ELLIPTIC_N_LOCAL:].copy()),
        "timestep": torch.from_numpy(timestep.copy()),
        "y": torch.from_numpy(y),
        "edge_index": torch.from_numpy(np.stack([src, dst])).long(),  # txId1 -> txId2 (money flow)
    }


LOADERS = {"elliptic": _load_elliptic}


@lru_cache(maxsize=4)
def load_base(dataset: str, data_root: str = "") -> dict:
    os.makedirs(CACHE_DIR, exist_ok=True)
    # key the cache on the folder the data comes from, so a synthetic copy is never
    # mistaken for the real dataset (data/ can hold both)
    import hashlib

    src = (
        os.path.dirname(os.path.abspath(_find("elliptic_txs_features.csv", data_root)))
        if dataset == "elliptic"
        else data_root
    )
    cache = os.path.join(CACHE_DIR, f"{dataset}_{hashlib.md5(src.encode()).hexdigest()[:8]}_base.pt")
    if os.path.exists(cache):
        return torch.load(cache)
    base = LOADERS[dataset](data_root)
    torch.save(base, cache)
    return base


# ---------------------------------------------------------------------------
# Config -> PyG Data
# ---------------------------------------------------------------------------
def _shuffle_edges_within_timestep(edge_index: torch.Tensor, timestep: torch.Tensor, seed: int) -> torch.Tensor:
    """Degree-preserving rewiring (A4): permute edge targets among edges of the
    same timestep. Every node keeps its in- and out-degree; the wiring is random."""
    rng = np.random.default_rng(seed)
    src, dst = edge_index.numpy()
    ts = timestep.numpy()[src]
    order_src = np.argsort(ts, kind="stable")
    order_dst = np.lexsort((rng.random(len(ts)), ts))  # same groups, random order inside each
    new_dst = np.empty_like(dst)
    new_dst[order_src] = dst[order_dst]
    return torch.from_numpy(np.stack([src, new_dst]))


def _with_neighbour_means(x: torch.Tensor, edge_index: torch.Tensor, hops: int) -> torch.Tensor:
    """[x, mean_nbr(x), mean_nbr(mean_nbr(x)), ...]: hand-made message passing, so models
    without a graph (RF, XGBoost, MLP) can use neighbourhood information. Isolated nodes get 0."""
    from torch_geometric.utils import scatter

    n = x.size(0)
    src, dst = edge_index
    parts, h = [x], x
    for _ in range(hops):
        h = scatter(h[src], dst, dim=0, dim_size=n, reduce="mean")
        parts.append(h)
    return torch.cat(parts, dim=1)


def _range_mask(t: torch.Tensor, lo: int, hi: int) -> torch.Tensor:
    return (t >= lo) & (t <= hi)


def build_graph(base: dict, cfg: Config) -> Data:
    timestep = base["timestep"]
    y = base["y"]
    n = y.numel()

    # ---- edges -------------------------------------------------------------
    edge_index = base["edge_index"]
    if cfg.graph == "shuffled":
        edge_index = _shuffle_edges_within_timestep(edge_index, timestep, seed=cfg.seeds[0])
    elif cfg.graph == "identity":
        edge_index = torch.empty(2, 0, dtype=torch.long)
    elif cfg.graph != "real":
        raise ValueError(f"unknown graph option {cfg.graph!r}")

    if cfg.edge_direction == "undirected":
        edge_index = to_undirected(edge_index, num_nodes=n)
    elif cfg.edge_direction == "out":  # aggregate from the transactions a node pays into
        edge_index = edge_index.flip(0)
    elif cfg.edge_direction != "in":  # "in": aggregate from the transactions paying into a node
        raise ValueError(f"unknown edge_direction {cfg.edge_direction!r}")
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = coalesce(edge_index, num_nodes=n)
    if cfg.edge_drop > 0:  # robustness: sparser graph for training and test
        edge_index = drop_edges(edge_index, cfg.edge_drop, seed=cfg.seeds[0], n=n)
    if cfg.edge_add > 0:  # robustness: random same-timestep edges for training and test
        edge_index = add_random_edges(edge_index, timestep, cfg.edge_add, seed=cfg.seeds[0])

    # ---- masks -------------------------------------------------------------
    labeled = y >= 0
    train_nodes = _range_mask(timestep, cfg.train_start, cfg.train_end)
    train_mask = labeled & train_nodes
    val_mask = labeled & _range_mask(timestep, cfg.val_start, cfg.val_end)
    test_mask = labeled & _range_mask(timestep, cfg.test_start, cfg.test_end)

    # ---- features ----------------------------------------------------------
    x = node_features(base, cfg, edge_index, train_nodes)

    return Data(
        x=x.float(),
        edge_index=edge_index,
        y=y,
        timestep=timestep,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=n,
    )


# ---------------------------------------------------------------------------
# Features (shared with the analyses, which re-run it with noise)
# ---------------------------------------------------------------------------
def node_features(
    base: dict,
    cfg: Config,
    edge_index: torch.Tensor,
    train_nodes: torch.Tensor,
    noise_sigma: float = 0.0,
    noise_seed: int = 0,
) -> torch.Tensor:
    """Feature matrix for `cfg`. Transforms are always fitted on the clean training rows;
    `noise_sigma` > 0 adds Gaussian noise in rank (normal-score) space
    to every node *before* the model's own transform, so the same perturbation reaches every model."""
    n = base["y"].numel()
    timestep = base["timestep"]
    if cfg.node_features == "constant":
        return torch.ones(n, 1)
    if cfg.node_features == "degree":
        return torch.log1p(degree(edge_index[1], n)).unsqueeze(1)
    if cfg.node_features != "real":
        raise ValueError(f"unknown node_features option {cfg.node_features!r}")
    parts = []
    if cfg.include_timestep:
        parts.append(timestep.float().unsqueeze(1))
    parts.append(base["x_local"])
    if cfg.features == "all":
        parts.append(base["x_agg"])
    elif cfg.features != "local":
        raise ValueError(f"unknown features option {cfg.features!r}")
    x_clean = torch.cat(parts, dim=1)
    x = x_clean
    if noise_sigma > 0:
        # noise in rank space: map each feature to a normal through its training quantiles, add
        # N(0, sigma^2), map back. Raw Elliptic features are heavy-tailed, so noise scaled by the raw
        # std would swamp every typical value; this keeps the perturbation meaningful for every model.
        from sklearn.preprocessing import QuantileTransformer

        qn = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=0)
        qn.fit(x_clean[train_nodes].numpy())
        g = np.random.default_rng(noise_seed)
        z = qn.transform(x_clean.numpy())
        x = torch.from_numpy(qn.inverse_transform(z + noise_sigma * g.standard_normal(z.shape)).astype(np.float32))
    if cfg.feature_transform == "quantile":
        # rank-based: maps each feature to a normal through its training-step quantiles,
        # removing the heavy tails that trees ignore but neural nets do not
        from sklearn.preprocessing import QuantileTransformer

        qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=0)
        qt.fit(x_clean[train_nodes].numpy())
        ref = torch.from_numpy(qt.transform(x_clean[train_nodes].numpy()).astype(np.float32))
        x = torch.from_numpy(qt.transform(x.numpy()).astype(np.float32))
    elif cfg.feature_transform == "standard":
        ref = x_clean[train_nodes]
    else:
        raise ValueError(f"unknown feature_transform {cfg.feature_transform!r}")
    # standardise with statistics from (clean) training timesteps only (no test leakage)
    mean, std = ref.mean(0), ref.std(0)
    std[std < 1e-6] = 1.0
    x = (x - mean) / std
    if cfg.neighbour_features > 0:
        x = _with_neighbour_means(x, edge_index, cfg.neighbour_features)
    return x.float()


# ---------------------------------------------------------------------------
# Graph perturbations (robustness). All take and return an undirected, coalesced edge_index.
# ---------------------------------------------------------------------------
def _undirected_pairs(edge_index: torch.Tensor) -> torch.Tensor:
    src, dst = edge_index
    return edge_index[:, src < dst]


def _symmetric(pairs: torch.Tensor, n: int) -> torch.Tensor:
    ei, _ = remove_self_loops(to_undirected(pairs, num_nodes=n))
    return coalesce(ei, num_nodes=n)


def drop_edges(edge_index: torch.Tensor, p: float, seed: int, n: int) -> torch.Tensor:
    """Remove a random fraction p of the undirected edges."""
    pairs = _undirected_pairs(edge_index)
    g = torch.Generator().manual_seed(seed)
    keep = torch.rand(pairs.size(1), generator=g) >= p
    return _symmetric(pairs[:, keep], n)


def _same_step_partner(u: torch.Tensor, timestep: torch.Tensor, pool: torch.Tensor, g) -> torch.Tensor:
    """For each node in u, a uniformly random node of `pool` from the same timestep (-1 if none)."""
    ts_pool = timestep[pool]
    order = torch.argsort(ts_pool, stable=True)
    pool_sorted, ts_sorted = pool[order], ts_pool[order]
    T = int(timestep.max()) + 1
    counts = torch.bincount(ts_sorted, minlength=T)
    starts = torch.zeros(T + 1, dtype=torch.long)
    starts[1:] = torch.cumsum(counts, 0)
    tu = timestep[u]
    cu = counts[tu]
    off = (torch.rand(len(u), generator=g) * cu.clamp(min=1)).long()
    v = pool_sorted[(starts[tu] + off).clamp(max=len(pool_sorted) - 1)] if len(pool_sorted) else torch.full_like(u, -1)
    return torch.where(cu > 0, v, torch.full_like(u, -1))


def add_random_edges(edge_index: torch.Tensor, timestep: torch.Tensor, frac: float, seed: int) -> torch.Tensor:
    """Add frac * |E| random undirected edges, each inside one timestep (as all real edges are)."""
    n = timestep.numel()
    m = int(frac * _undirected_pairs(edge_index).size(1))
    g = torch.Generator().manual_seed(seed)
    u = torch.randint(0, n, (m,), generator=g)
    v = _same_step_partner(u, timestep, torch.arange(n), g)
    return _symmetric(torch.cat([_undirected_pairs(edge_index), torch.stack([u, v])], 1), n)


def add_label_edges(
    edge_index: torch.Tensor,
    timestep: torch.Tensor,
    sources: torch.Tensor,
    partners: torch.Tensor,
    per_node: int,
    seed: int,
) -> torch.Tensor:
    """Give every node in `sources` `per_node` new edges to random `partners` of its own timestep
    (camouflage: illicit -> licit; framing: licit -> illicit)."""
    n = timestep.numel()
    g = torch.Generator().manual_seed(seed)
    u = sources.repeat_interleave(per_node)
    v = _same_step_partner(u, timestep, partners, g)
    ok = v >= 0
    return _symmetric(torch.cat([_undirected_pairs(edge_index), torch.stack([u[ok], v[ok]])], 1), n)


def describe(data: Data) -> str:
    def counts(mask):
        yy = data.y[mask]
        return f"{int(mask.sum()):>6} labeled ({int((yy == 1).sum())} illicit, {(yy == 1).float().mean() * 100:.1f}%)"

    return (
        f"nodes={data.num_nodes} edges={data.edge_index.size(1)} features={data.x.size(1)}\n"
        f"  train: {counts(data.train_mask)}\n"
        f"  val:   {counts(data.val_mask)}\n"
        f"  test:  {counts(data.test_mask)}"
    )
