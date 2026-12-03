"""Shared pieces of the train / evaluate pipeline: the configuration (defaults = the best settings in the report),
seeding, data loading, model building and the evaluation metrics. train.py and evaluate.py both import this file.

Every hyperparameter left unset on the command line takes the report's value for the chosen model and relation:
DEFAULTS holds the per-model values, RELATION_DEFAULTS the few that differ per relation.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from dataloader import EDGE_TYPES, describe, load_yelpchi
from models import MODELS

# Best configuration of each model in the 70/10/20 sweeps (report, Section 2), selected on validation ROC-AUC.
DEFAULTS = {
    "graphsage": dict(edge_type="net_rur", epochs=300, patience=50, lr=5e-3, weight_decay=0.0,
                      hidden_channels=256, num_layers=3, dropout=0.2, norm="batch_norm", skip_connections=True,
                      aggr="mean", num_neighbours=[25, 10, 10], batch_size=512, eval_batch_size=2048),
    "clustergcn": dict(edge_type="net_rur", epochs=300, patience=50, lr=5e-3, weight_decay=0.0,
                       hidden_channels=256, num_layers=3, dropout=0.3, norm="batch_norm", skip_connections=True,
                       num_parts=50, clusters_per_batch=5, diag_lambda=0.0),
    "pprgo": dict(edge_type="net_rur", epochs=150, patience=30, lr=5e-3, weight_decay=0.0,
                  hidden_channels=256, num_layers=3, dropout=0.2, norm="none",
                  alpha=0.1, topk=64, eps=1e-4, K=2, eval_Ks=[2, 5, 10, 20, 50], batch_size=512),
    "mlp": dict(edge_type="net_rur", epochs=300, patience=50, lr=5e-3, weight_decay=0.0,
                hidden_channels=256, num_layers=3, dropout=0.2, norm="batch_norm", batch_size=512),
}
# Settings whose best value depends on the relation (report: fixed configuration and PPRGo ablation tables).
DENSE = ("homo", "net_rsr", "net_rtr")
RELATION_DEFAULTS = {
    "graphsage": {e: dict(batch_size=4096) for e in DENSE},   # 512-node batches would redo the graph ~60x per epoch
    "pprgo": {"homo": dict(alpha=0.5, topk=64), "net_rsr": dict(alpha=0.5, topk=32), "net_rtr": dict(alpha=0.5, topk=32)},
}
# Constructor arguments of each model (everything else is the training schedule).
MODEL_ARGS = {
    "graphsage": ("hidden_channels", "num_layers", "dropout", "norm", "skip_connections", "aggr", "num_neighbours",
                  "batch_size", "eval_batch_size"),
    "clustergcn": ("hidden_channels", "num_layers", "dropout", "norm", "skip_connections", "num_parts",
                   "clusters_per_batch", "diag_lambda"),
    "pprgo": ("hidden_channels", "num_layers", "dropout", "norm", "alpha", "topk", "eps", "K", "batch_size"),
    "mlp": ("hidden_channels", "num_layers", "dropout", "norm", "batch_size"),
}
METRICS = ("roc_auc", "auprc", "macro_f1", "macro_f1_tuned", "acc")
METRIC_NAMES = {"roc_auc": "ROC-AUC", "auprc": "AUPRC", "macro_f1": "macro-F1 (0.5)",
                "macro_f1_tuned": "macro-F1 (tuned)", "acc": "accuracy"}


def str2bool(value):
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true / false, got {value!r}")


def build_parser(description):
    """Command-line options shared by train.py (all of them) and evaluate.py (data and device)."""
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--data_path", default="data/yelp.zip", help="YelpChi.mat, or a .zip containing it")
    parser.add_argument("--output_path", required=True, help="run folder: checkpoints, logs and metrics go here")
    parser.add_argument("--edge_type", choices=EDGE_TYPES, help="relation: homo | net_rur | net_rsr | net_rtr")
    parser.add_argument("--train_pct", type=float, default=70)
    parser.add_argument("--val_pct", type=float, default=10)
    parser.add_argument("--test_pct", type=float, default=20)
    parser.add_argument("--split_seed", type=int, default=42, help="fixes the split; the same for every seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="model initialisation seeds")
    parser.add_argument("--device", default="auto", help='"auto", "cuda", "cuda:1" or "cpu"')
    parser.add_argument("--log_every", type=int, default=25, help="print an epoch line every N epochs")
    # Training schedule and hyperparameters: unset -> the report's value (DEFAULTS / RELATION_DEFAULTS).
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int, help="early stopping: epochs without a better validation ROC-AUC")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--hidden_channels", type=int)
    parser.add_argument("--num_layers", type=int)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--norm", choices=["batch_norm", "none"], help="normalisation after each hidden layer")
    parser.add_argument("--skip_connections", type=str2bool, help="GraphSAGE / Cluster-GCN: residual connections")
    parser.add_argument("--batch_size", type=int, help="GraphSAGE / PPRGo / MLP: training nodes per step")
    parser.add_argument("--eval_batch_size", type=int, help="GraphSAGE: nodes per layer-wise inference batch")
    parser.add_argument("--aggr", choices=["mean", "max", "sum"], help="GraphSAGE: neighbour aggregator")
    parser.add_argument("--num_neighbours", type=int, nargs="+", help="GraphSAGE: sampled neighbours per hop")
    parser.add_argument("--num_parts", type=int, help="Cluster-GCN: METIS partitions")
    parser.add_argument("--clusters_per_batch", type=int, help="Cluster-GCN: clusters per training step")
    parser.add_argument("--diag_lambda", type=float, help="Cluster-GCN: weight of the diagonal enhancement")
    parser.add_argument("--alpha", type=float, help="PPRGo: teleport probability")
    parser.add_argument("--topk", type=int, help="PPRGo: PPR neighbours kept per training node")
    parser.add_argument("--eps", type=float, help="PPRGo: push approximation tolerance")
    parser.add_argument("--K", type=int, help="PPRGo: APPNP steps at inference (used for early stopping)")
    parser.add_argument("--eval_Ks", type=int, nargs="+",
                        help="PPRGo: evaluate.py scores every seed at these K and reports the best on validation")
    return parser


def resolve(args):
    """Fill every unset option with the report's value for this model and relation."""
    defaults = DEFAULTS[args.model]
    if args.edge_type is None:
        args.edge_type = defaults["edge_type"]
    per_relation = RELATION_DEFAULTS.get(args.model, {}).get(args.edge_type, {})
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, per_relation.get(key, value))
    return args


def get_device(name):
    return torch.device(name if name != "auto" else "cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_data(cfg, device):
    print(f"Loading YelpChi ({cfg.edge_type}), split {cfg.train_pct:g}/{cfg.val_pct:g}/{cfg.test_pct:g} "
          f"(split seed {cfg.split_seed}) on {device}...", flush=True)
    data = load_yelpchi(cfg.data_path, cfg.edge_type, cfg.train_pct, cfg.val_pct, cfg.test_pct,
                        cfg.split_seed).to(device)
    print(describe(data), flush=True)
    return data


def model_hparams(cfg):
    return {k: getattr(cfg, k) for k in MODEL_ARGS[cfg.model]}


def build_model(cfg, num_features, device):
    return MODELS[cfg.model](num_features, 2, **model_hparams(cfg)).to(device)


def fraud_prob(logits, mask):
    return logits[mask].softmax(dim=-1)[:, 1].cpu().numpy()


def best_threshold(prob, y_true):
    """The fraud-probability threshold (0.01 to 0.99) that maximises macro-F1."""
    grid = np.linspace(0.01, 0.99, 99)
    return float(grid[np.argmax([f1_score(y_true, prob >= t, average="macro", zero_division=0) for t in grid])])


def metrics(prob, y_true, threshold):
    pred = prob >= 0.5
    return {"roc_auc": float(roc_auc_score(y_true, prob)), "auprc": float(average_precision_score(y_true, prob)),
            "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "macro_f1_tuned": float(f1_score(y_true, prob >= threshold, average="macro", zero_division=0)),
            "acc": float((pred == y_true).mean()), "threshold": threshold}


def evaluate_logits(logits, data):
    """Validation and test metrics; the macro-F1 threshold is tuned on validation and applied to test."""
    val_prob, test_prob = fraud_prob(logits, data.val_mask), fraud_prob(logits, data.test_mask)
    y_val, y_test = data.y[data.val_mask].cpu().numpy(), data.y[data.test_mask].cpu().numpy()
    threshold = best_threshold(val_prob, y_val)
    return {"val": metrics(val_prob, y_val, threshold), "test": metrics(test_prob, y_test, threshold)}


def summarise(results):
    """Mean / std over seeds of each metric, per split."""
    return {split: {m: {"mean": float(np.mean([r[split][m] for r in results])),
                        "std": float(np.std([r[split][m] for r in results]))} for m in METRICS}
            for split in ("val", "test")}


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))
