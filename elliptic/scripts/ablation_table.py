"""Final + ablation table for one or more models, from fetched Kaggle results.

    python scripts/ablation_table.py clustergcn
    python scripts/ablation_table.py pprgo clustergcn graphsage --csv results/analysis/ablations.csv

Reads results/kaggle/elliptic_<model>_ablations<suffix>_j*/ (suffix defaults to _nocw,
the tuned setting for every GNN). Deltas are against the model's `final` run.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLS = [
    ("test_illicit_f1", "test F1"),
    ("test_pr_auc", "PR-AUC"),
    ("test_pre_shutdown_illicit_f1", "F1 35-42"),
    ("test_post_shutdown_illicit_f1", "F1 43-49"),
    ("val_illicit_f1", "val F1"),
]


def load(model: str, suffix: str) -> dict[str, dict]:
    out = {}
    pattern = os.path.join(
        ROOT,
        "results",
        "kaggle",
        f"elliptic_{model}_ablations{suffix}_j*",
        "results",
        "elliptic",
        "*",
        model,
        "summary.json",
    )
    for f in glob.glob(pattern):
        out[f.split(os.sep)[-3]] = json.load(open(f))["metrics"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--suffix", default="_nocw")
    ap.add_argument("--csv", default="")
    a = ap.parse_args()

    csv_rows = []
    for model in a.models:
        runs = load(model, a.suffix)
        if not runs:
            print(f"{model}: no results for elliptic_{model}_ablations{a.suffix}_j*")
            continue
        final = runs.get("final", {})
        print(f"\n== {model} ({len(runs)} runs)")
        print(f"{'tag':<30}" + "".join(f"{name:>15}" for _, name in COLS) + f"{'dF1':>8}{'dPR':>8}")
        for tag in sorted(runs, key=lambda t: (t != "final", t)):
            m = runs[tag]
            cells = [m.get(k, {"mean": float("nan"), "std": 0}) for k, _ in COLS]
            d = lambda k: m[k]["mean"] - final[k]["mean"] if final and k in m else float("nan")
            print(
                f"{tag:<30}"
                + "".join(f"{c['mean']:>9.3f}±{c['std']:.3f}" for c in cells)
                + f"{d('test_illicit_f1'):>+8.3f}{d('test_pr_auc'):>+8.3f}"
            )
            csv_rows.append([model, tag] + [f"{c['mean']:.4f}" for c in cells] + [f"{c['std']:.4f}" for c in cells])
    if a.csv and csv_rows:
        os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
        with open(a.csv, "w") as f:
            f.write("model,tag," + ",".join(k for k, _ in COLS) + "," + ",".join(f"{k}_std" for k, _ in COLS) + "\n")
            f.writelines(",".join(r) + "\n" for r in csv_rows)
        print("\n->", a.csv)


if __name__ == "__main__":
    main()
