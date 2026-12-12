"""Entry point: `python -m gnnproj.run --model mlp --tag baseline ...`

Writes, under <out_dir>/<dataset>/<tag>/<model>/:
  seed<k>.json      full result (config, val/test metrics, per-timestep, history, efficiency)
  seed<k>.npz       P(illicit) (+ embeddings if enabled) for labeled val/test nodes
  summary.json      mean / std over seeds
and appends one row per seed to <out_dir>/runs.csv for cross-experiment tables.
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

from .config import Config, parse_args
from .data import build_graph, describe, load_base

SUMMARY_KEYS = {
    "test_illicit_f1": lambda r: r["test"]["illicit_f1"],
    "test_illicit_precision": lambda r: r["test"]["illicit_precision"],
    "test_illicit_recall": lambda r: r["test"]["illicit_recall"],
    "test_macro_f1": lambda r: r["test"]["macro_f1"],
    "test_pr_auc": lambda r: r["test"]["pr_auc"],
    "test_pre_shutdown_illicit_f1": lambda r: (r["test_temporal"]["pre_shutdown"] or {}).get("illicit_f1"),
    "test_post_shutdown_illicit_f1": lambda r: (r["test_temporal"]["post_shutdown"] or {}).get("illicit_f1"),
    "val_illicit_f1": lambda r: r["val"]["illicit_f1"],
    # hybrids (--stack): the GNN's own result, before the tree stage
    "gnn_only_test_illicit_f1": lambda r: r.get("gnn_only", {}).get("test", {}).get("illicit_f1"),
    "gnn_only_test_pr_auc": lambda r: r.get("gnn_only", {}).get("test", {}).get("pr_auc"),
    "mean_epoch_time_s": lambda r: r["efficiency"]["mean_epoch_time_s"],
    "total_train_time_s": lambda r: r["efficiency"]["total_train_time_s"],
    "inference_time_s": lambda r: r["efficiency"]["inference_time_s"],
    "peak_gpu_mem_mb": lambda r: r["efficiency"]["peak_gpu_mem_mb"],
    "params": lambda r: r["efficiency"]["params"],
}


def _summarise(results: list[dict]) -> dict:
    out = {}
    for key, get in SUMMARY_KEYS.items():
        vals = [get(r) for r in results]
        vals = [v for v in vals if v is not None and not (isinstance(v, float) and np.isnan(v))]
        if vals:
            out[key] = {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
    return out


def _append_csv(path: str, row: dict) -> None:
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)


def main(argv: list[str] | None = None) -> dict:
    cfg: Config = parse_args(argv)
    base = load_base(cfg.dataset, cfg.data_root)
    data = build_graph(base, cfg)
    print(f"\n=== {cfg.dataset} | model={cfg.model} | tag={cfg.tag} ===")
    print(describe(data), flush=True)

    if cfg.model in ("rf", "xgb"):
        from .baselines import run_tree as runner
    else:
        from .train import run_gnn as runner
    if cfg.stack:
        from .baselines import stack_on_embeddings

        gnn_runner = runner

        def runner(cfg, data, seed):  # noqa: F811  GNN, then a tree on [features, embedding]
            return stack_on_embeddings(cfg, data, seed, *gnn_runner(cfg, data, seed))

    out = os.path.join(cfg.out_dir, cfg.dataset, cfg.tag, cfg.model)
    os.makedirs(out, exist_ok=True)
    eval_idx = np.where((data.val_mask | data.test_mask).numpy())[0]

    results = []
    for seed in cfg.seeds:
        result, preds = runner(cfg, data, seed)
        result = {"config": cfg.to_dict(), "seed": seed, **result}
        results.append(result)
        with open(os.path.join(out, f"seed{seed}.json"), "w") as f:
            json.dump(result, f, indent=1)
        if cfg.save_preds:
            arrays = {
                "node_idx": eval_idx,
                "prob": preds["prob"][eval_idx],
                "y": data.y.numpy()[eval_idx],
                "timestep": data.timestep.numpy()[eval_idx],
                "split": np.where(data.test_mask.numpy()[eval_idx], "test", "val"),
            }
            if "embedding" in preds and cfg.save_embeddings:
                arrays["embedding"] = preds["embedding"][eval_idx]
            np.savez_compressed(os.path.join(out, f"seed{seed}.npz"), **arrays)

        row = {"dataset": cfg.dataset, "tag": cfg.tag, "model": cfg.model, "seed": seed}
        row.update({k: get(result) for k, get in SUMMARY_KEYS.items()})
        _append_csv(os.path.join(cfg.out_dir, "runs.csv"), row)
        print(
            f"  seed {seed}: test illicit F1={result['test']['illicit_f1']:.4f} "
            f"macro F1={result['test']['macro_f1']:.4f} PR-AUC={result['test']['pr_auc']:.4f} "
            f"(val F1={result['val']['illicit_f1']:.4f}, best epoch={result['best_epoch']})",
            flush=True,
        )

    summary = {"config": cfg.to_dict(), "metrics": _summarise(results)}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    m = summary["metrics"]
    print(
        f"  >> {cfg.model}/{cfg.tag}: test illicit F1 {m['test_illicit_f1']['mean']:.4f} "
        f"± {m['test_illicit_f1']['std']:.4f} over {len(results)} seeds",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    main(sys.argv[1:])
