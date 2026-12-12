"""Retraining experiment: fixed model (trained once on 1-29) vs retrained model (trained on 1..t-1 for each t).

    python scripts/analyze_retrain.py                 # all models that have retrain_t* runs
    python scripts/analyze_retrain.py --models rf pprgo

For every seed, the retrained model's test predictions (one model per t) are pooled over
35-49 and scored exactly like the fixed model: all test steps, pre-shutdown (35-42) and
post-shutdown (43-49), with the 0.5 threshold. Outputs:
    results/analysis/retrain_summary.csv     pooled metrics, mean and std over seeds
    results/analysis/retrain_per_timestep.csv
    results/analysis/retrain_per_timestep.png
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gnnproj.metrics import classification_metrics  # noqa: E402

# fixed-model run to compare against: (tag, class_weight, feature_transform) it must have used.
# Old and new runs share tags (final, retrain_t*, fixed_1_34); the filters tell them apart.
SETUPS = {
    # original preprocessing: standardised features everywhere
    "standard": {
        "rf": ("baseline", True, "standard"),  # validation prefers balanced weights for RF
        "mlp": ("baseline_nocw", False, "standard"),
        "pprgo": ("final", False, "standard"),
        "clustergcn": ("final", False, "standard"),
        "graphsage": ("final", False, "standard"),
    },
    # after the quantile re-run: neural models on quantile features (RF keeps standard; its val prefers it).
    # class weights per model are the re-tuned choice (filled in from the qtune results)
    "quantile": {
        "rf": ("baseline", True, "standard"),
        "mlp": ("final", False, "quantile"),
        "pprgo": ("final", True, "quantile"),
        "clustergcn": ("final", False, "quantile"),
        "graphsage": ("final", False, "quantile"),
        "gatv2": ("final", False, "quantile"),
    },
}
FIXED = SETUPS["standard"]
SHUTDOWN = 43
SETTINGS = ("fixed", "fixed_1_34", "retrained")  # trained on 1-29 / on 1-34 / on 1..t-1 for each t


def run_dirs(tag: str, model: str, class_weight: bool | None = None, transform: str | None = None) -> list[str]:
    """Result folders for (tag, model) across all fetched Kaggle jobs and local runs."""
    pattern_roots = glob.glob(os.path.join(ROOT, "results", "kaggle", "*", "results", "elliptic")) + [
        os.path.join(ROOT, "results", "elliptic")
    ]
    out = []
    for r in pattern_roots:
        d = os.path.join(r, tag, model)
        summ = os.path.join(d, "summary.json")
        if not os.path.exists(summ):
            continue
        c = json.load(open(summ))["config"]
        if class_weight is not None and c["class_weight"] != class_weight:
            continue
        if transform is not None and c.get("feature_transform", "standard") != transform:
            continue
        out.append(d)
    return out


def load_test(d: str) -> dict[int, dict]:
    """seed -> test predictions."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, "seed*.npz"))):
        z = np.load(f)
        m = z["split"] == "test"
        seed = int(os.path.basename(f)[4:-4])
        out[seed] = {k: z[k][m] for k in ("node_idx", "prob", "y", "timestep")}
    return out


def fixed_preds(model: str):
    tag, cw, tr = FIXED[model]
    dirs = run_dirs(tag, model, cw, tr)
    if not dirs:
        return None
    return load_test(dirs[0])


def control_preds(model: str):
    """One model trained on 1-34 (all data before the test window), never retrained."""
    dirs = run_dirs("fixed_1_34", model, *FIXED[model][1:])
    return load_test(dirs[0]) if dirs else None


def retrained_preds(model: str, prefix: str = "retrain"):
    _, cw, tr = FIXED[model]
    per_seed = defaultdict(list)
    steps = []
    for t in range(35, 50):
        dirs = run_dirs(f"{prefix}_t{t}", model, cw, tr)
        if not dirs:
            continue
        steps.append(t)
        for seed, p in load_test(dirs[0]).items():
            per_seed[seed].append(p)
    pooled = {s: {k: np.concatenate([p[k] for p in ps]) for k in ps[0]} for s, ps in per_seed.items()}
    return pooled, steps


def score(p: dict, steps: list[int]) -> dict:
    keep = np.isin(p["timestep"], steps)
    y, prob, ts = p["y"][keep], p["prob"][keep], p["timestep"][keep]
    out = {}
    for name, m in (("all", np.ones_like(ts, bool)), ("pre", ts < SHUTDOWN), ("post", ts >= SHUTDOWN)):
        if m.any():
            c = classification_metrics(y[m], prob[m])
            out.update(
                {f"{name}_f1": c["illicit_f1"], f"{name}_pr_auc": c["pr_auc"], f"{name}_recall": c["illicit_recall"]}
            )
    for t in steps:
        m = ts == t
        out[f"t{t}_f1"] = classification_metrics(y[m], prob[m])["illicit_f1"]
    return out


def mean_std(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", choices=sorted(SETUPS), default="standard")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "analysis"))
    ap.add_argument(
        "--variants",
        nargs="*",
        default=[],
        help="extra retraining variants by tag prefix, e.g. retrain_nograph retrain_win10",
    )
    a = ap.parse_args()
    global FIXED
    FIXED = SETUPS[a.setup]
    a.models = a.models or list(FIXED)
    if a.setup != "standard":
        a.out = os.path.join(a.out, a.setup)
    os.makedirs(a.out, exist_ok=True)

    results = {}
    for model in a.models:
        retr, steps = retrained_preds(model)
        fixed = fixed_preds(model)
        if not retr:
            continue
        if fixed is None:
            print(f"{model}: retrain runs found for t={steps} but no fixed run {FIXED[model]}; skipping")
            continue
        results[model] = {
            "fixed": mean_std([score(p, steps) for p in fixed.values()]),
            "retrained": mean_std([score(p, steps) for p in retr.values()]),
            "steps": steps,
        }
        for v in a.variants:
            vp, vsteps = retrained_preds(model, v)
            if vp and vsteps == steps:
                results[model][v] = mean_std([score(p, steps) for p in vp.values()])
        control = control_preds(model)
        if control:
            results[model]["fixed_1_34"] = mean_std([score(p, steps) for p in control.values()])

    if not results:
        sys.exit("nothing to analyse yet")

    cols = ["all_f1", "all_pr_auc", "pre_f1", "pre_pr_auc", "post_f1", "post_pr_auc", "post_recall"]
    with open(os.path.join(a.out, "retrain_summary.csv"), "w") as f:
        f.write("model,setting,steps," + ",".join(f"{c},{c}_std" for c in cols) + "\n")
        print(f"{'model':<11}{'setting':<10}" + "".join(f"{c:>15}" for c in cols))
        for model, r in results.items():
            for setting in [x for x in SETTINGS + tuple(a.variants) if x in r]:
                s = r[setting]
                vals = [s.get(c, (float("nan"), float("nan"))) for c in cols]
                f.write(
                    f"{model},{setting},{r['steps'][0]}-{r['steps'][-1]},"
                    + ",".join(f"{m:.4f},{sd:.4f}" for m, sd in vals)
                    + "\n"
                )
                print(f"{model:<11}{setting:<10}" + "".join(f"{m:>9.3f}±{sd:.3f}" for m, sd in vals))
            if r["steps"] != list(range(35, 50)):
                print(f"  ({model}: only t={r['steps']} available so far)")

    with open(os.path.join(a.out, "retrain_per_timestep.csv"), "w") as f:
        f.write("model,setting,timestep,f1,f1_std\n")
        for model, r in results.items():
            for setting in [x for x in SETTINGS + tuple(a.variants) if x in r]:
                for t in r["steps"]:
                    m, sd = r[setting][f"t{t}_f1"]
                    f.write(f"{model},{setting},{t},{m:.4f},{sd:.4f}\n")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping the plot")
        return
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.4), sharey=True, squeeze=False)
    for ax, (model, r) in zip(axes[0], results.items()):
        for setting, style in [
            (x, st) for x, st in zip(SETTINGS + tuple(a.variants), ("o--", "^:", "s-", "d-", "v-", "x-")) if x in r
        ]:
            m = np.array([r[setting][f"t{t}_f1"][0] for t in r["steps"]])
            sd = np.array([r[setting][f"t{t}_f1"][1] for t in r["steps"]])
            ax.plot(r["steps"], m, style, ms=3, label=setting)
            ax.fill_between(r["steps"], m - sd, m + sd, alpha=0.2)
        ax.axvline(SHUTDOWN - 0.5, color="grey", lw=0.8, ls=":")
        ax.set_title(model)
        ax.set_xlabel("test timestep")
    axes[0][0].set_ylabel("illicit F1")
    axes[0][0].legend(frameon=False)
    fig.tight_layout()
    path = os.path.join(a.out, "retrain_per_timestep.png")
    fig.savefig(path, dpi=150)
    print("plot ->", path)


if __name__ == "__main__":
    main()
