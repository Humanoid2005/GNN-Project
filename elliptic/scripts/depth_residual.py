"""Depth x residual ablation and the per-layer over-smoothing measurements.

    python scripts/depth_residual.py

Reads the runs in results/runs
    results/runs/elliptic_deep_*/        tags deep_ln_L{2,4,8,12}, deep_res_ln_L{4,8,12}
    results/runs/elliptic_oversmooth_*/  tags os_deep_ln_L12, os_deep_res_ln_L12 (--layer_stats true)
and the earlier depth runs without LayerNorm (results/analysis/quantile/ablations_<model>.csv).

Writes to results/analysis/quantile/:
    depth_residual.csv / .png    test illicit F1 vs depth: no LN (old), LN, LN + residual
    oversmoothing.csv / .png     per-layer neighbour difference, spread and class separation
"""

from __future__ import annotations

import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "results", "runs")
OUT = os.path.join(ROOT, "results", "analysis", "quantile")
MODELS = {"mlp": "MLP", "pprgo": "PPRGo", "clustergcn": "Cluster-GCN", "graphsage": "GraphSAGE", "gatv2": "GATv2"}
DEPTHS = (2, 4, 8, 12)
OLD_TAGS = {2: "final", 4: "abl_A3_layers_4", 8: "abl_A3_layers_8"}  # earlier runs, no LayerNorm
METRIC_KEYS = ("test_illicit_f1", "test_pr_auc", "val_illicit_f1", "test_pre_shutdown_illicit_f1")


def summaries(job_glob: str) -> dict:
    """(model, tag) -> summary metrics, for every run under the matching job folders."""
    out = {}
    for f in glob.glob(os.path.join(RUNS, job_glob, "**", "summary.json"), recursive=True):
        parts = f.split(os.sep)
        out[(parts[-2], parts[-3])] = json.load(open(f))["metrics"]
    return out


def seed_results(tag: str, model: str) -> list[dict]:
    pattern = os.path.join(RUNS, "elliptic_oversmooth_*", "elliptic", tag, model, "seed*.json")
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]


def depth_table() -> list[dict]:
    res = summaries("elliptic_deep_*")
    rows = []
    for model in MODELS:
        old = {}
        with open(os.path.join(OUT, f"ablations_{model}.csv")) as f:
            for r in csv.DictReader(f):
                old[r["tag"]] = r
        for depth in DEPTHS:
            tag = OLD_TAGS.get(depth)
            if tag in old:
                rows.append(
                    dict(
                        model=model,
                        layers=depth,
                        variant="noLN_nores",
                        test_illicit_f1=float(old[tag]["test_illicit_f1"]),
                        test_illicit_f1_std=float(old[tag]["test_illicit_f1_std"]),
                    )
                )
            # at 2 layers there is no hidden -> hidden layer, so the residual run equals the plain one
            for variant, tag in (
                ("LN_nores", f"deep_ln_L{depth}"),
                ("LN_res", f"deep_ln_L{depth}" if depth == 2 else f"deep_res_ln_L{depth}"),
            ):
                m = res[(model, tag)]
                row = dict(model=model, layers=depth, variant=variant)
                row.update({k: round(m[k]["mean"], 4) for k in METRIC_KEYS})
                row["test_illicit_f1_std"] = round(m["test_illicit_f1"]["std"], 4)
                row["mean_epoch_time_s"] = round(m["mean_epoch_time_s"]["mean"], 3)
                rows.append(row)
    return rows


def plot_depth(rows: list[dict]) -> None:
    style = {
        "noLN_nores": ("#9aa0a6", ":", "s", "no LayerNorm, no residual"),
        "LN_nores": ("#d9534f", "--", "o", "LayerNorm, no residual"),
        "LN_res": ("#1f6feb", "-", "D", "LayerNorm + residual"),
    }
    fig, axs = plt.subplots(1, len(MODELS), figsize=(18, 3.8), sharey=True)
    for ax, (model, name) in zip(axs, MODELS.items()):
        for variant, (color, ls, marker, label) in style.items():
            pts = sorted(
                (r["layers"], r["test_illicit_f1"], r["test_illicit_f1_std"])
                for r in rows
                if r["model"] == model and r["variant"] == variant
            )
            if pts:
                x, y, s = zip(*pts)
                ax.errorbar(x, y, yerr=s, color=color, ls=ls, marker=marker, capsize=3, label=label, lw=1.8, ms=5)
        ax.set_title(name)
        ax.set_xticks(DEPTHS)
        ax.set_xlabel("layers")
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 0.85)
    axs[0].set_ylabel("test illicit F1 (5 seeds)")
    axs[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "depth_residual.png"), dpi=150)


OS_METRICS = (
    ("dirichlet", "neighbour difference\n(Dirichlet / spread)"),
    ("spread", "spread (0 = all nodes\nidentical in a timestep)"),
    ("class_sep", "illicit vs licit\nseparation"),
)
OS_VARIANTS = {
    "os_deep_ln_L12": ("none", "#d9534f", "--", "LayerNorm, no residual"),
    "os_deep_res_ln_L12": ("res", "#1f6feb", "-", "LayerNorm + residual"),
}


def oversmoothing() -> None:
    rows = []
    fig, axs = plt.subplots(len(OS_METRICS), len(MODELS), figsize=(18, 8.5), sharex=True)
    for c, (model, name) in enumerate(MODELS.items()):
        for tag, (variant, color, ls, label) in OS_VARIANTS.items():
            runs = seed_results(tag, model)
            f1 = np.mean([r["test"]["illicit_f1"] for r in runs])
            for phase in ("init", "trained"):
                for key, _ in OS_METRICS + (("mad_global", ""), ("mad_neighbour", "")):
                    a = np.array([[d[key] for d in r["layer_stats"][phase]] for r in runs])
                    for layer, (mean, std) in enumerate(zip(a.mean(0), a.std(0))):
                        rows.append(
                            dict(model=model, variant=variant, phase=phase, layer=layer, metric=key,
                                 mean=round(float(mean), 4), std=round(float(std), 4))
                        )  # fmt: skip
            for r, (key, ylabel) in enumerate(OS_METRICS):
                a = np.array([[d[key] for d in run["layer_stats"]["trained"]] for run in runs])
                x = np.arange(a.shape[1])
                ax = axs[r, c]
                ax.plot(x, a.mean(0), color=color, ls=ls, lw=2, label=f"{label} (F1 {f1:.2f})" if r == 0 else None)
                ax.fill_between(x, a.mean(0) - a.std(0), a.mean(0) + a.std(0), color=color, alpha=0.15)
                if c == 0:
                    ax.set_ylabel(ylabel)
                ax.grid(alpha=0.3)
        axs[0, c].set_title(
            name if model not in ("mlp", "pprgo") else f"{name} ({'no graph' if model == 'mlp' else 'MLP part'})"
        )
        axs[0, c].legend(fontsize=7.5, frameon=False, loc="lower left")
        axs[-1, c].set_xlabel("layer (0 = input features)")
    for r in range(len(OS_METRICS)):
        hi = max(a.get_ylim()[1] for a in axs[r])
        for a in axs[r]:
            a.set_ylim(0, hi)
    fig.suptitle("Over-smoothing across the layers of 12-layer models (trained; test timesteps; mean ± std, 5 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "oversmoothing.png"), dpi=140)
    with open(os.path.join(OUT, "oversmoothing.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    rows = depth_table()
    keys = ["model", "layers", "variant", "test_illicit_f1", "test_illicit_f1_std"]
    keys += [k for k in dict.fromkeys(k for r in rows for k in r) if k not in keys]
    with open(os.path.join(OUT, "depth_residual.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    plot_depth(rows)
    oversmoothing()
    print(f"wrote depth_residual.csv/.png and oversmoothing.csv/.png to {OUT}")


if __name__ == "__main__":
    main()
