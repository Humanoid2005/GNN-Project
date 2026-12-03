"""Evaluate the checkpoints of a run made by train.py on the validation and test nodes.

The run is rebuilt from <run_dir>/config.json (same model, relation, split and hyperparameters), each seed's best
checkpoint is loaded, and validation and test are scored: ROC-AUC, AUPRC, accuracy, and macro-F1 both at 0.5 and at
the threshold that maximises it on validation. Written to <run_dir>:
    metrics.json            per-seed and mean / std metrics, training info and the configuration
    evaluation_scores.txt   readable summary

PPRGo only uses K (APPNP steps) at inference, so every seed is scored at each K of eval_Ks; the K with the best mean
validation ROC-AUC is reported (test never picks it), and all K are listed.

    python3 evaluate.py --run_dir outputs/net_rur/graphsage
"""
import argparse
import json
from argparse import Namespace
from pathlib import Path

import torch

from pipeline import (METRIC_NAMES, METRICS, build_model, evaluate_logits, get_device, load_data, model_hparams,
                      save_json, summarise)


def format_summary(cfg, summary, train_info, k_search=None, best_K=None):
    lines = [f"{cfg.model} on {cfg.edge_type} | split {cfg.train_pct:g}/{cfg.val_pct:g}/{cfg.test_pct:g} | "
             f"seeds {cfg.seeds}", f"hyperparameters: {model_hparams(cfg)}", "",
             f"{'metric':<18}{'validation':>20}{'test':>20}"]
    for m in METRICS:
        cells = [f"{summary[s][m]['mean']:.4f} ± {summary[s][m]['std']:.4f}" for s in ("val", "test")]
        lines.append(f"{METRIC_NAMES[m]:<18}{cells[0]:>20}{cells[1]:>20}")
    lines.append("")
    for r in train_info:
        mem = f"{r['peak_gpu_mem_gb']:.2f} GB" if r.get("peak_gpu_mem_gb") is not None else "n/a"
        lines.append(f"seed {r['seed']}: best epoch {r['best_epoch']} of {r['epochs_run']} | {r['train_time_s']:.0f}s "
                     f"({r['time_per_epoch_s']:.2f}s / epoch) | peak GPU memory {mem}")
    if k_search:
        lines += ["", f"PPRGo inference K (selected on validation ROC-AUC): K = {best_K}",
                  f"{'K':>4}{'val ROC-AUC':>20}{'test ROC-AUC':>20}{'test AUPRC':>20}"]
        for K, s in k_search.items():
            cells = [f"{s[sp][m]['mean']:.4f} ± {s[sp][m]['std']:.4f}"
                     for sp, m in (("val", "roc_auc"), ("test", "roc_auc"), ("test", "auprc"))]
            lines.append(f"{K:>4}" + "".join(f"{c:>20}" for c in cells) + ("   <- selected" if K == best_K else ""))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="the --output_path given to train.py")
    parser.add_argument("--data_path", help="override the dataset path saved in config.json")
    parser.add_argument("--device", default="auto", help='"auto", "cuda", "cuda:1" or "cpu"')
    parser.add_argument("--eval_Ks", type=int, nargs="+", help="PPRGo: override the K values to score")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    cfg = Namespace(**json.loads((run_dir / "config.json").read_text()))
    if args.data_path:
        cfg.data_path = args.data_path
    if args.eval_Ks:
        cfg.eval_Ks = args.eval_Ks
    train_info = json.loads((run_dir / "train_summary.json").read_text())["per_seed"]
    device = get_device(args.device)
    data = load_data(cfg, device)

    Ks = (cfg.eval_Ks or [cfg.K]) if cfg.model == "pprgo" else [None]
    by_K = {K: [] for K in Ks}
    for info in train_info:
        seed = info["seed"]
        model = build_model(cfg, data.num_features, device)
        model.load_state_dict(torch.load(run_dir / "checkpoints" / f"seed{seed}.pt", map_location=device,
                                         weights_only=True))
        for K in Ks:
            if K is not None:
                model.propagate.K = K
            result = {"seed": seed, **evaluate_logits(model.predict(data), data)}
            by_K[K].append(result)
        r = by_K[Ks[0]][-1]
        print(f"  seed {seed} | val ROC-AUC {r['val']['roc_auc']:.4f} | test ROC-AUC {r['test']['roc_auc']:.4f} | "
              f"test AUPRC {r['test']['auprc']:.4f}" + (f" (K = {Ks[0]})" if Ks[0] is not None else ""), flush=True)

    extra, k_search, best_K = {}, None, Ks[0]
    if cfg.model == "pprgo":
        k_search = {K: summarise(results) for K, results in by_K.items()}
        best_K = max(k_search, key=lambda K: k_search[K]["val"]["roc_auc"]["mean"])
        extra = {"best_K": best_K, "k_search": {str(K): v for K, v in k_search.items()}}
    per_seed = by_K[best_K]
    summary = summarise(per_seed)
    save_json({"config": vars(cfg), "summary": summary, **extra, "per_seed": per_seed, "train_info": train_info},
              run_dir / "metrics.json")
    text = format_summary(cfg, summary, train_info, k_search, best_K)
    (run_dir / "evaluation_scores.txt").write_text(text + "\n")
    print("\n" + text, flush=True)


if __name__ == "__main__":
    main()
