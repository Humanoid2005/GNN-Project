"""Tree baselines on node features: Random Forest (Weber et al., 2019) and XGBoost.

Both also serve as the second stage of the GNN + tree hybrids (`--stack rf|xgb`),
where they are fitted on [features, GNN embedding].
"""

from __future__ import annotations

import time

import numpy as np
from torch_geometric.data import Data

from .config import Config
from .train import evaluate


def fit_tree(
    kind: str,
    x: np.ndarray,
    y: np.ndarray,
    train: np.ndarray,
    seed: int,
    kwargs: dict,
    class_weight: bool,
    return_model: bool = False,
):
    """Fit on the training rows, return (P(illicit) for every row, train s, inference s, device)."""
    device = "cpu"
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier

        kw = {"n_estimators": 50, "max_features": 50, "n_jobs": -1}  # Weber et al. settings
        kw.update(kwargs)
        if class_weight:
            kw.setdefault("class_weight", "balanced")
        if isinstance(kw.get("max_features"), int):
            kw["max_features"] = min(kw["max_features"], x.shape[1])
        clf = RandomForestClassifier(random_state=seed, **kw)
    elif kind == "xgb":
        import torch
        from xgboost import XGBClassifier

        device = "cuda" if torch.cuda.is_available() else "cpu"
        kw = {
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "n_jobs": -1,
        }
        kw.update(kwargs)
        if class_weight:
            ytr = y[train]
            kw.setdefault("scale_pos_weight", float((ytr == 0).sum() / max((ytr == 1).sum(), 1)))
        clf = XGBClassifier(random_state=seed, device=device, **kw)
    else:
        raise ValueError(f"unknown tree model {kind!r}")

    t0 = time.perf_counter()
    clf.fit(x[train], y[train])
    train_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    prob = clf.predict_proba(x)[:, list(clf.classes_).index(1)]
    out = (prob.astype(np.float32), train_time, time.perf_counter() - t0, device)
    return out + (clf,) if return_model else out


def run_tree(cfg: Config, data: Data, seed: int) -> tuple[dict, dict]:
    prob, train_time, inference_time, device, clf = fit_tree(
        cfg.model,
        data.x.numpy(),
        data.y.numpy(),
        data.train_mask.numpy(),
        seed,
        cfg.model_kwargs,
        cfg.class_weight,
        return_model=True,
    )
    result = evaluate(cfg, data, prob)
    if cfg.analysis:
        from .analysis import run_analysis

        result["analysis"] = run_analysis(cfg, data, device, seed, clf=clf)
    result.update(
        best_epoch=None,
        epochs_run=None,
        history=[],
        efficiency={
            "params": None,
            "prepare_time_s": 0.0,
            "mean_epoch_time_s": None,
            "total_train_time_s": train_time,
            "inference_time_s": inference_time,
            "peak_gpu_mem_mb": None,
            "device": device,
        },
    )
    return result, {"prob": prob}


def stack_on_embeddings(cfg: Config, data: Data, seed: int, gnn_result: dict, preds: dict) -> tuple[dict, dict]:
    """Hybrid: tree model on [features, GNN embedding]; the GNN's own metrics are kept under `gnn_only`."""
    emb = preds["embedding"]
    x = np.concatenate([data.x.numpy(), emb], axis=1)
    # trees get their own class-weight default: balanced for RF (its tuned setting), off for XGBoost
    kw = dict(cfg.stack_kwargs)
    cw = kw.pop("class_weight", cfg.stack == "rf")
    prob, train_time, inference_time, device = fit_tree(
        cfg.stack, x, data.y.numpy(), data.train_mask.numpy(), seed, kw, cw
    )
    result = evaluate(cfg, data, prob)
    gnn_only = {k: gnn_result[k] for k in ("val", "test", "test_temporal") if k in gnn_result}
    result.update({k: gnn_result[k] for k in ("best_epoch", "epochs_run", "history", "model_info") if k in gnn_result})
    eff = dict(gnn_result["efficiency"])
    eff.update(stack_train_time_s=train_time, stack_inference_time_s=inference_time, stack_device=device)
    result.update(efficiency=eff, gnn_only=gnn_only)
    out = {"prob": prob}
    if cfg.save_embeddings:
        out["embedding"] = emb
    return result, out
