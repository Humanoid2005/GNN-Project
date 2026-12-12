"""Model registry. Each builder takes (cfg, data) and returns a BaseModel.

mlp (baseline), pprgo, clustergcn, graphsage, gatv2. Tree baselines (rf, xgb) live in
`gnnproj.baselines`.
"""

from __future__ import annotations

from ..config import Config
from .base import BaseModel, count_parameters
from .mlp import MLP


def _mlp(cfg: Config, data) -> BaseModel:
    return MLP(
        data.num_features,
        cfg.hidden,
        2,
        max(cfg.num_layers, 1),
        cfg.dropout,
        skip=cfg.model_kwargs.get("skip", "none"),
        norm=cfg.model_kwargs.get("norm", "none"),
    )


def _pprgo(cfg: Config, data) -> BaseModel:
    from .pprgo import PPRGo

    return PPRGo(data.num_features, cfg.hidden, max(cfg.num_layers, 1), cfg.dropout, **cfg.model_kwargs)


def _clustergcn(cfg: Config, data) -> BaseModel:
    from .clustergcn import ClusterGCN

    return ClusterGCN(data.num_features, cfg.hidden, max(cfg.num_layers, 1), cfg.dropout, **cfg.model_kwargs)


def _graphsage(cfg: Config, data) -> BaseModel:
    from .graphsage import GraphSAGE

    return GraphSAGE(data.num_features, cfg.hidden, max(cfg.num_layers, 1), cfg.dropout, **cfg.model_kwargs)


def _gatv2(cfg: Config, data) -> BaseModel:
    from .gatv2 import GATv2

    return GATv2(data.num_features, cfg.hidden, max(cfg.num_layers, 1), cfg.dropout, **cfg.model_kwargs)


MODELS = {
    "mlp": _mlp,
    "pprgo": _pprgo,
    "clustergcn": _clustergcn,
    "graphsage": _graphsage,
    "gatv2": _gatv2,
}


def build_model(cfg: Config, data) -> BaseModel:
    if cfg.model not in MODELS:
        raise ValueError(f"unknown model {cfg.model!r}; available: {sorted(MODELS)} (+ 'rf', 'xgb')")
    return MODELS[cfg.model](cfg, data)


__all__ = ["BaseModel", "MODELS", "build_model", "count_parameters"]
