"""Model-agnostic training loop with early stopping, evaluation and efficiency logging."""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data

from .config import Config
from .metrics import best_threshold, classification_metrics, temporal_breakdown
from .models import build_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(cfg: Config) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def class_weights(data: Data) -> torch.Tensor:
    """Inverse-frequency weights over the training labels: n / (2 * n_c)."""
    y = data.y[data.train_mask]
    counts = torch.bincount(y, minlength=2).float().clamp(min=1)
    return counts.sum() / (2 * counts)


def evaluate(cfg: Config, data: Data, prob: np.ndarray, threshold: float | None = None) -> dict:
    """Metrics on val and test given P(illicit) for every node."""
    y = data.y.numpy()
    t = data.timestep.numpy()
    val, test = data.val_mask.numpy(), data.test_mask.numpy()
    if threshold is None:
        threshold = best_threshold(y[val], prob[val]) if cfg.tune_threshold else 0.5
    return {
        "threshold": threshold,
        "val": classification_metrics(y[val], prob[val], threshold),
        "test": classification_metrics(y[test], prob[test], threshold),
        "test_temporal": temporal_breakdown(y[test], prob[test], t[test], threshold, cfg.shutdown_step),
    }


def run_gnn(cfg: Config, data: Data, seed: int) -> tuple[dict, dict]:
    """Train one model with one seed. Returns (result dict, predictions dict)."""
    set_seed(seed)
    device = get_device(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(cfg, data).to(device)
    t0 = time.perf_counter()
    model.prepare(data, device)
    _sync(device)
    prepare_time = time.perf_counter() - t0

    stats = {}
    if cfg.layer_stats:
        from .oversmoothing import layer_stats

        stats["init"] = layer_stats(model.layer_outputs(), data)

    weight = class_weights(data).to(device) if cfg.class_weight else None
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    val_idx = torch.where(data.val_mask)[0]
    y_val = data.y[val_idx].numpy()
    best_score, best_epoch, best_state = -np.inf, 0, None
    history, epoch_times = [], []
    epochs_since_best = 0

    for epoch in range(1, cfg.epochs + 1):
        _sync(device)
        t0 = time.perf_counter()
        loss = model.train_epoch(data, optimizer, loss_fn, device)
        _sync(device)
        epoch_times.append(time.perf_counter() - t0)

        if epoch % cfg.eval_every and epoch != cfg.epochs:
            continue
        prob_val = torch.softmax(model.predict(data, device, idx=val_idx), dim=1)[:, 1].numpy()
        val_metrics = classification_metrics(y_val, prob_val, 0.5)
        score = val_metrics[cfg.select_metric]
        history.append({"epoch": epoch, "loss": loss, **{f"val_{k}": v for k, v in val_metrics.items()}})

        if not cfg.early_stopping:
            continue
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_since_best = 0
        else:
            epochs_since_best += cfg.eval_every
            if epochs_since_best >= cfg.patience:
                break

    if cfg.early_stopping:
        model.load_state_dict(best_state)
    else:
        best_epoch = len(epoch_times)  # final weights are used

    # inference latency: one warm-up pass, then a timed pass over the whole graph
    model.predict(data, device)
    _sync(device)
    t0 = time.perf_counter()
    logits = model.predict(data, device)
    _sync(device)
    inference_time = time.perf_counter() - t0

    prob = torch.softmax(logits, dim=1)[:, 1].numpy()
    result = evaluate(cfg, data, prob)
    result.update(
        best_epoch=best_epoch,
        epochs_run=len(epoch_times),
        model_info=getattr(model, "info", {}),
        history=history,
        efficiency={
            "params": count_parameters(model),
            "prepare_time_s": prepare_time,
            "mean_epoch_time_s": float(np.mean(epoch_times)),
            "total_train_time_s": float(np.sum(epoch_times)),
            "inference_time_s": inference_time,
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
            "device": str(device),
        },
    )
    if cfg.layer_stats:
        stats["trained"] = layer_stats(model.layer_outputs(), data)
        result["layer_stats"] = stats
    preds = {"prob": prob}
    emb = model.embed(data, device) if (cfg.save_embeddings or cfg.stack) else None
    if emb is not None:
        preds["embedding"] = emb.numpy()
    if cfg.analysis:
        from .analysis import run_analysis

        result["analysis"] = run_analysis(cfg, data, device, seed, model=model)
    return result, preds
