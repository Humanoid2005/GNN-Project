"""Experiment configuration shared by every model and dataset.

Every field can be overridden from the command line as `--field value`
(booleans accept true/false, dict fields accept a JSON string).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class Config:
    # ---- what to run -------------------------------------------------------
    dataset: str = "elliptic"
    model: str = "mlp"  # mlp | rf | xgb | graphsage | clustergcn | pprgo | gatv2
    tag: str = "default"  # groups runs, e.g. "baseline", "abl_identity"
    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    data_root: str = ""  # empty -> search /kaggle/input and ./data
    out_dir: str = "results"

    # ---- data / ablation switches ------------------------------------------
    features: str = "all"  # all (local+aggregated) | local          (B1)
    include_timestep: bool = False  # timestep column as a feature (off: it cannot generalise to unseen steps)
    node_features: str = "real"  # real | constant | degree               (A2)
    graph: str = "real"  # real | identity | shuffled             (A1, A4)
    edge_direction: str = "undirected"  # undirected | in | out                  (B2)
    feature_transform: str = "standard"  # standard | quantile (rank -> normal, fit on train steps)
    edge_drop: float = 0.0  # robustness: drop this fraction of edges (training and test)
    edge_add: float = 0.0  # robustness: add this fraction of random same-timestep edges
    neighbour_features: int = 0  # append mean-of-neighbours features for 1..k hops (graph info for RF/XGB/MLP)

    # temporal split (inclusive ranges). Shrink train_end for B4.
    train_start: int = 1
    train_end: int = 29
    val_start: int = 30
    val_end: int = 34
    test_start: int = 35
    test_end: int = 49
    shutdown_step: int = 43  # dark-market shutdown; test metrics are also split here

    # ---- optimisation ------------------------------------------------------
    epochs: int = 2000
    patience: int = 200  # early stopping on the validation metric (in epochs)
    early_stopping: bool = True  # false: train all `epochs`, keep the final weights (retraining runs)
    eval_every: int = 1  # validate every N epochs (raise for large graphs)
    lr: float = 1e-2
    weight_decay: float = 5e-4
    hidden: int = 128
    num_layers: int = 2  # (A3)
    dropout: float = 0.3
    class_weight: bool = True  # inverse-frequency weighted loss        (B3)
    select_metric: str = "illicit_f1"  # validation metric for model selection
    tune_threshold: bool = False  # pick the decision threshold on val instead of 0.5

    # model-specific knobs (e.g. {"aggr": "max", "fanout": [10, 10]})
    model_kwargs: dict = field(default_factory=dict)

    # hybrid: after training the GNN, fit a tree model on [features, GNN embedding]
    stack: str = ""  # "" | rf | xgb
    stack_kwargs: dict = field(default_factory=dict)

    # post-training analyses on the trained model (see analysis.py): "" | all | comma list of
    # robustness, importance, ig, attention, gnnexplainer
    analysis: str = ""
    analysis_kwargs: dict = field(default_factory=dict)

    # ---- bookkeeping -------------------------------------------------------
    save_preds: bool = True  # P(illicit) for labeled val/test nodes (error analysis)
    layer_stats: bool = False  # per-layer over-smoothing measures at init and after training
    save_embeddings: bool = False  # penultimate embeddings for labeled test nodes (t-SNE)
    device: str = "auto"

    def to_dict(self) -> dict:
        return asdict(self)


def _str2bool(v: str) -> bool:
    if v.lower() in ("1", "true", "yes", "y"):
        return True
    if v.lower() in ("0", "false", "no", "n"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {v!r}")


def parse_args(argv: list[str] | None = None) -> Config:
    parser = argparse.ArgumentParser(description="GNN project experiment runner")
    defaults = Config()
    for f in fields(Config):
        default = getattr(defaults, f.name)
        name = f"--{f.name}"
        if isinstance(default, bool):
            parser.add_argument(name, type=_str2bool, default=default)
        elif isinstance(default, list):
            parser.add_argument(name, type=int, nargs="+", default=default)
        elif isinstance(default, dict):
            parser.add_argument(name, type=json.loads, default=default)
        else:
            parser.add_argument(name, type=type(default), default=default)
    return Config(**vars(parser.parse_args(argv)))
