"""Post-training analyses on a trained model (Milestone 3: robustness and explainability).

Enabled with `--analysis all` (or a comma list); results go into each seed's JSON under
"analysis". Everything is measured on the labelled test nodes (35-49) of the model that
was just trained on clean data.

robustness    test-time perturbations, model trained on the clean graph:
              - edge drop: remove a random share of edges (1.0 = no graph at test time)
              - edge add: random edges inside a timestep (noise in the graph)
              - camouflage: every illicit test node gets k edges to random licit nodes of its
                timestep (an evader mixing with honest users) -> illicit recall
              - framing: every licit test node gets k edges to random illicit nodes -> licit FPR
              - feature noise: Gaussian noise in rank space (each feature mapped to a normal
                through its training quantiles, noise added, mapped back), applied *before* the
                model's own feature transform, so trees and neural nets get the same noise
importance    permutation importance on the test period: each feature (and the local /
              aggregated groups) shuffled across test-period nodes, drop in PR-AUC and F1.
              Model-agnostic, so it compares RF with the neural models directly.
ig            integrated gradients (32 steps, zero baseline = training mean) for a fixed sample
              of illicit and licit test nodes, over the node's whole receptive field: how much of
              the attribution sits on the node itself vs its neighbours (by neighbour label and
              hop), and local vs aggregated features.
attention     GATv2 only: attention on the self loop vs neighbours, and on illicit / licit /
              unknown neighbours, compared with uniform attention.
gnnexplainer  message-passing GNNs: GNNExplainer edge and feature masks for illicit test nodes.

analysis_kwargs: n_targets (per class, default 200), ig_steps (32), gnnexplainer_nodes (60),
gnnexplainer_epochs (100), importance_repeats (1).
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch_geometric.utils import k_hop_subgraph

from .data import add_label_edges, add_random_edges, drop_edges, load_base, node_features
from .metrics import classification_metrics

ALL = ("robustness", "importance", "ig", "attention", "gnnexplainer")  # + "noise": feature noise only
EDGE_DROP = (0.1, 0.25, 0.5, 0.75, 1.0)
EDGE_ADD = (0.1, 0.5, 1.0)
CAMOUFLAGE = (1, 3, 5)
NOISE = (0.1, 0.25, 0.5, 1.0)  # std of the noise in normal-score units


def _metrics(y, prob, ts, shutdown) -> dict:
    c = classification_metrics(y, prob)
    pred = prob >= 0.5
    out = {k: c[k] for k in ("illicit_f1", "illicit_precision", "illicit_recall", "pr_auc", "roc_auc")}
    out["fpr"] = float((pred & (y == 0)).sum() / max((y == 0).sum(), 1))
    pre, post = ts < shutdown, ts >= shutdown
    out["pre_f1"] = classification_metrics(y[pre], prob[pre])["illicit_f1"] if pre.any() else float("nan")
    out["post_pr_auc"] = classification_metrics(y[post], prob[post])["pr_auc"] if post.any() else float("nan")
    return out


class Scorer:
    """P(illicit) on the labelled test nodes under modified features / edges; restores the model after."""

    def __init__(self, cfg, data, device, model=None, clf=None):
        self.cfg, self.data, self.device, self.model, self.clf = cfg, data, device, model, clf
        self.test_idx = torch.where(data.test_mask)[0]
        self.y = data.y[self.test_idx].numpy()
        self.ts = data.timestep[self.test_idx].numpy()

    def _set_x(self, x):
        m = self.model
        xd = x.to(self.device)
        if hasattr(m, "_data_on_device"):
            m._data_on_device.x = xd
        if isinstance(getattr(m, "x", None), torch.Tensor):
            m.x = xd

    def probs(self, x=None, edge_index=None) -> np.ndarray:
        if self.clf is not None:  # tree model: features only
            xx = (self.data.x if x is None else x)[self.test_idx].numpy()
            return self.clf.predict_proba(xx)[:, list(self.clf.classes_).index(1)]
        m = self.model
        if edge_index is not None:
            d = copy.copy(self.data)
            d.edge_index = edge_index
            if x is not None:
                d.x = x
            m.prepare(d, self.device)
        elif x is not None:
            self._set_x(x)
        logits = m.predict(self.data, self.device, idx=self.test_idx)
        if edge_index is not None:
            m.prepare(self.data, self.device)
        elif x is not None:
            self._set_x(self.data.x)
        return torch.softmax(logits.float(), 1)[:, 1].numpy()

    def score(self, prob) -> dict:
        return _metrics(self.y, prob, self.ts, self.cfg.shutdown_step)


# ---------------------------------------------------------------------------
def feature_noise(sc: Scorer, base, seed: int) -> dict:
    data, cfg = sc.data, sc.cfg
    out = {"clean": sc.score(sc.probs())}
    train_nodes = (data.timestep >= cfg.train_start) & (data.timestep <= cfg.train_end)
    for s in NOISE:
        x = node_features(base, cfg, data.edge_index, train_nodes, noise_sigma=s, noise_seed=seed)
        out[f"noise_{s}"] = sc.score(sc.probs(x=x))
    return out


def robustness(sc: Scorer, base, seed: int, graph_model: bool) -> dict:
    data, cfg = sc.data, sc.cfg
    n = data.num_nodes
    out = feature_noise(sc, base, seed)
    if not graph_model or cfg.edge_direction != "undirected":
        return out
    ei = data.edge_index
    for p in EDGE_DROP:
        out[f"edge_drop_{p}"] = sc.score(sc.probs(edge_index=drop_edges(ei, p, seed, n)))
    for f in EDGE_ADD:
        out[f"edge_add_{f}"] = sc.score(sc.probs(edge_index=add_random_edges(ei, data.timestep, f, seed)))
    test_period = data.timestep >= cfg.test_start
    illicit = torch.where(test_period & (data.y == 1))[0]
    licit = torch.where(test_period & (data.y == 0))[0]
    for k in CAMOUFLAGE:
        out[f"camouflage_{k}"] = sc.score(
            sc.probs(edge_index=add_label_edges(ei, data.timestep, illicit, licit, k, seed))
        )
        out[f"framing_{k}"] = sc.score(sc.probs(edge_index=add_label_edges(ei, data.timestep, licit, illicit, k, seed)))
    return out


def importance(sc: Scorer, n_local: int, seed: int, repeats: int = 1) -> dict:
    data, cfg = sc.data, sc.cfg
    rows = torch.where(data.timestep >= cfg.test_start)[0]  # permute among all test-period nodes
    g = torch.Generator().manual_seed(seed)
    clean = sc.score(sc.probs())

    def permuted(cols):
        drops_pr, drops_f1 = [], []
        for _ in range(repeats):
            x = data.x.clone()
            perm = rows[torch.randperm(len(rows), generator=g)]
            x[rows[:, None], cols[None, :]] = data.x[perm[:, None], cols[None, :]]
            s = sc.score(sc.probs(x=x))
            drops_pr.append(clean["pr_auc"] - s["pr_auc"])
            drops_f1.append(clean["illicit_f1"] - s["illicit_f1"])
        return float(np.mean(drops_pr)), float(np.mean(drops_f1))

    F = data.x.size(1)
    groups = {"local": torch.arange(0, min(n_local, F)), "aggregated": torch.arange(n_local, F)}
    out = {"clean": clean, "groups": {}}
    for name, cols in groups.items():
        if len(cols):
            pr, f1 = permuted(cols)
            out["groups"][name] = {"pr_auc_drop": pr, "f1_drop": f1}
    per = [permuted(torch.tensor([j])) for j in range(F)]
    out["feature_pr_auc_drop"] = [p for p, _ in per]
    out["feature_f1_drop"] = [f for _, f in per]
    return out


# ---------------------------------------------------------------------------
def _targets(data, n_per_class: int) -> torch.Tensor:
    """Fixed sample of labelled test nodes (same for every model and seed)."""
    rng = np.random.default_rng(0)
    test = data.test_mask.numpy()
    y = data.y.numpy()
    picks = []
    for c in (1, 0):
        idx = np.where(test & (y == c))[0]
        picks.append(rng.choice(idx, min(n_per_class, len(idx)), replace=False))
    return torch.from_numpy(np.concatenate(picks))


def _csr(edge_index, n):
    src, dst = edge_index
    order = torch.argsort(dst, stable=True)
    col = src[order]
    rowptr = torch.zeros(n + 1, dtype=torch.long)
    rowptr[1:] = torch.cumsum(torch.bincount(dst, minlength=n), 0)
    return rowptr, col


def _receptive_field(model, data, i: int, device):
    """(nodes, f) where f maps inputs [S, len(nodes), F] to the illicit-minus-licit logit [S] of node i."""
    name = type(model).__name__
    if name == "MLP":
        nodes = torch.tensor([i])
        return nodes, lambda xs: (lambda o: o[:, 1] - o[:, 0])(model(xs[:, 0]))
    if name == "PPRGo":
        nbr, w = model.nbr[i].cpu(), model.w[i].cpu()
        uniq, inv = torch.unique(nbr, return_inverse=True)
        wu = torch.zeros(len(uniq)).scatter_add_(0, inv, w)
        keep = wu > 0
        nodes, wu = uniq[keep], wu[keep].to(device)

        def f(xs):
            h = model.mlp(xs)
            o = (wu[None, :, None] * h).sum(1)
            return o[:, 1] - o[:, 0]

        return nodes, f
    # message-passing GNNs (GraphSAGE, GATv2, Cluster-GCN): exact k-hop subgraph
    L = len(model.convs)
    nodes, ei, mapping, _ = k_hop_subgraph(i, L, data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes)
    ei = ei.to(device)
    t = int(mapping[0])

    def f(xs):
        S, m, F = xs.shape
        eib = torch.cat([ei + s * m for s in range(S)], 1)
        o = model(xs.reshape(S * m, F), eib).view(S, m, 2)[:, t]
        return o[:, 1] - o[:, 0]

    return nodes, f


def integrated_gradients(model, data, device, n_local: int, n_per_class: int, steps: int) -> dict:
    model.eval()
    n = data.num_nodes
    rowptr, col = _csr(data.edge_index, n)
    x_all = data.x.to(device)
    y = data.y
    F = data.x.size(1)
    acc = {
        c: {"self_abs": torch.zeros(F), "self_signed": torch.zeros(F), "nbr_abs": torch.zeros(F), "n": 0}
        for c in (0, 1)
    }
    rows, skipped = [], 0
    alphas = ((torch.arange(steps) + 0.5) / steps).to(device)
    for i in _targets(data, n_per_class).tolist():
        nodes, f = _receptive_field(model, data, i, device)
        m = len(nodes)
        if m * F * steps > 4e8:  # very large hub neighbourhoods: skip (recorded)
            skipped += 1
            continue
        x0 = x_all[nodes.to(device)]
        chunk = max(1, int(4e7 // (m * F)))
        grad = torch.zeros_like(x0)
        for a in alphas.split(chunk):
            xs = (a[:, None, None] * x0[None]).requires_grad_(True)
            (g,) = torch.autograd.grad(f(xs).sum(), xs)
            grad += g.sum(0)
        attr = (x0 * grad / steps).detach().cpu()
        with torch.no_grad():
            fx = float(f(x0[None])[0])
            f0 = float(f(torch.zeros_like(x0)[None])[0])
        ab = attr.abs()
        tot = float(ab.sum()) + 1e-12
        is_self = nodes == i
        hop1 = torch.zeros(n, dtype=torch.bool)
        hop1[col[rowptr[i] : rowptr[i + 1]]] = True
        nb = ~is_self
        lab = y[nodes]
        node_tot = ab.sum(1)
        self_ab = ab[is_self].sum(0)
        c = int(y[i])
        acc[c]["self_abs"] += self_ab
        acc[c]["self_signed"] += attr[is_self].sum(0)
        acc[c]["nbr_abs"] += ab[nb].sum(0)
        acc[c]["n"] += 1
        rows.append(
            {
                "node": i,
                "y": c,
                "timestep": int(data.timestep[i]),
                "receptive_field": m,
                "degree": int(rowptr[i + 1] - rowptr[i]),
                "logit": fx,
                "completeness_err": float(attr.sum()) - (fx - f0),
                "self_share": float(node_tot[is_self].sum()) / tot,
                "hop1_share": float(node_tot[nb & hop1[nodes]].sum()) / tot,
                "illicit_nbr_share": float(node_tot[nb & (lab == 1)].sum()) / tot,
                "licit_nbr_share": float(node_tot[nb & (lab == 0)].sum()) / tot,
                "unknown_nbr_share": float(node_tot[nb & (lab == -1)].sum()) / tot,
                "n_illicit_nbr": int((nb & (lab == 1)).sum()),
                "n_licit_nbr": int((nb & (lab == 0)).sum()),
                "n_unknown_nbr": int((nb & (lab == -1)).sum()),
                "self_local_share": float(self_ab[:n_local].sum() / (self_ab.sum() + 1e-12)),
                "all_local_share": float(ab[:, :n_local].sum()) / tot,
            }
        )
    out = {"rows": rows, "skipped_large": skipped}
    for c, name in ((1, "illicit"), (0, "licit")):
        k = max(acc[c]["n"], 1)
        out[f"{name}_self_abs"] = (acc[c]["self_abs"] / k).tolist()
        out[f"{name}_self_signed"] = (acc[c]["self_signed"] / k).tolist()
        out[f"{name}_nbr_abs"] = (acc[c]["nbr_abs"] / k).tolist()
    return out


# ---------------------------------------------------------------------------
@torch.no_grad()
def gat_attention(model, data, device) -> dict:
    model.eval()
    idx = torch.where(data.test_mask)[0]
    nodes, ei, mapping, _ = k_hop_subgraph(
        idx, len(model.convs), data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes
    )
    x = model.x[nodes.to(device)]
    ei = ei.to(device)
    y_sub = data.y[nodes].to(device)
    tgt = mapping.to(device)
    out = {}
    for li, conv in enumerate(model.convs):
        h, (ea, alpha) = conv(x, ei, return_attention_weights=True)
        a = alpha.mean(1) if alpha.dim() > 1 else alpha  # average over heads
        src, dst = ea
        m = len(nodes)
        is_self = src == dst
        deg = torch.bincount(dst[~is_self], minlength=m).float()
        a_self = torch.zeros(m, device=device).scatter_add_(0, dst[is_self], a[is_self])
        mass = {}
        cnt = {}
        for lab, name in ((1, "illicit"), (0, "licit"), (-1, "unknown")):
            sel = (~is_self) & (y_sub[src] == lab)
            mass[name] = torch.zeros(m, device=device).scatter_add_(0, dst[sel], a[sel])
            cnt[name] = torch.bincount(dst[sel], minlength=m).float()
        ent = torch.zeros(m, device=device).scatter_add_(0, dst, -(a * torch.log(a.clamp(min=1e-12))))
        layer = {}
        for c, cname in ((1, "illicit"), (0, "licit")):
            t = tgt[y_sub[tgt] == c]
            t = t[deg[t] > 0]  # nodes with at least one neighbour
            d1 = deg[t] + 1
            r = {
                "n": int(len(t)),
                "self_attention": float(a_self[t].mean()),
                "self_uniform": float((1 / d1).mean()),
                "entropy_ratio": float((ent[t] / torch.log(d1).clamp(min=1e-12)).mean()),
            }
            for name in mass:
                has = cnt[name][t] > 0
                if has.any():
                    r[f"{name}_nbr_attention"] = float(mass[name][t][has].mean())
                    r[f"{name}_nbr_uniform"] = float((cnt[name][t][has] / d1[has]).mean())
                    r[f"n_with_{name}_nbr"] = int(has.sum())
            # nodes with both an illicit and a licit neighbour: attention per illicit vs per licit neighbour
            both = (cnt["illicit"][t] > 0) & (cnt["licit"][t] > 0)
            if both.any():
                per_ill = mass["illicit"][t][both] / cnt["illicit"][t][both]
                per_lic = mass["licit"][t][both] / cnt["licit"][t][both]
                r["per_illicit_over_per_licit"] = float((per_ill / per_lic.clamp(min=1e-12)).median())
                r["n_both"] = int(both.sum())
            layer[cname] = r
        out[f"layer{li + 1}"] = layer
        x = h if li == len(model.convs) - 1 else torch.relu(h)
    return out


def gnn_explainer(model, data, device, n_local: int, n_nodes: int, epochs: int) -> dict:
    from torch_geometric.explain import Explainer, GNNExplainer

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, edge_index):
            return self.m(x, edge_index)

    model.eval()
    explainer = Explainer(
        model=Wrap(model),
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",
        edge_mask_type="object",
        model_config=dict(mode="multiclass_classification", task_level="node", return_type="raw"),
    )
    targets = _targets(data, n_nodes)[:n_nodes]  # illicit nodes come first
    F = data.x.size(1)
    feat = torch.zeros(F)
    rows = []
    for i in targets.tolist():
        nodes, ei, mapping, _ = k_hop_subgraph(
            i, len(model.convs), data.edge_index, relabel_nodes=True, num_nodes=data.num_nodes
        )
        if ei.size(1) == 0 or len(nodes) > 20000:
            continue
        t = int(mapping[0])
        e = explainer(data.x[nodes].to(device), ei.to(device), index=t)
        em, nm = e.edge_mask.detach().cpu(), e.node_mask.detach().cpu()
        src, dst = ei
        into = dst == t
        lab = data.y[nodes][src]
        r = {
            "node": i,
            "edges": int(ei.size(1)),
            "mean_edge_mask": float(em.mean()),
            "into_target_mask": float(em[into].mean()) if into.any() else float("nan"),
        }
        for l, name in ((1, "illicit"), (0, "licit"), (-1, "unknown")):
            s = into & (lab == l)
            r[f"{name}_nbr_edge_mask"] = float(em[s].mean()) if s.any() else float("nan")
        self_nm = nm[t]
        r["self_local_share"] = float(self_nm[:n_local].sum() / (self_nm.sum() + 1e-12))
        r["self_node_mask_share"] = float(nm[t].sum() / (nm.sum() + 1e-12))
        feat += self_nm
        rows.append(r)
    return {"rows": rows, "self_feature_mask": (feat / max(len(rows), 1)).tolist()}


# ---------------------------------------------------------------------------
def run_analysis(cfg, data, device, seed: int, model=None, clf=None) -> dict:
    which = ALL if cfg.analysis == "all" else tuple(a.strip() for a in cfg.analysis.split(","))
    kw = cfg.analysis_kwargs
    base = load_base(cfg.dataset, cfg.data_root)
    n_local = base["x_local"].size(1) + int(cfg.include_timestep)  # columns [0, n_local) are local features
    sc = Scorer(cfg, data, device, model=model, clf=clf)
    is_gnn = model is not None and type(model).__name__ != "MLP"
    has_convs = model is not None and hasattr(model, "convs")
    out, timing = {}, {}
    if model is not None:
        model.eval()
    jobs = {
        "robustness": lambda: robustness(sc, base, seed, graph_model=is_gnn),
        "noise": lambda: feature_noise(sc, base, seed),
        "importance": lambda: importance(sc, n_local, seed, kw.get("importance_repeats", 1)),
        "ig": (
            lambda: integrated_gradients(model, data, device, n_local, kw.get("n_targets", 200), kw.get("ig_steps", 32))
        )
        if model is not None
        else None,
        "attention": (lambda: gat_attention(model, data, device)) if type(model).__name__ == "GATv2" else None,
        "gnnexplainer": (
            lambda: gnn_explainer(
                model, data, device, n_local, kw.get("gnnexplainer_nodes", 60), kw.get("gnnexplainer_epochs", 100)
            )
        )
        if has_convs
        else None,
    }
    if clf is not None and hasattr(clf, "feature_importances_"):
        out["mdi_importance"] = clf.feature_importances_.tolist()
    for name in which:
        fn = jobs.get(name)
        if fn is None:
            continue
        t0 = time.perf_counter()
        try:
            out[name] = fn()
        except Exception as e:  # keep the other analyses if one fails
            import traceback

            out[name] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]}
        timing[name] = time.perf_counter() - t0
        print(f"    analysis {name}: {timing[name]:.1f}s", flush=True)
    out["n_local"] = n_local
    out["timing_s"] = timing
    if model is not None:
        model.prepare(data, device)  # leave the model as it was
    return out
