"""Summarise the robustness / explainability runs (`--analysis`, tag "analysis") and the
train-and-test edge perturbation runs (tags rob_train_*).

    python scripts/summarize_analysis.py

Writes to results/analysis/quantile/:
  robustness_test_time.csv, robustness_train_test.csv, robustness.png
  importance_groups.csv, importance_top_features.csv, importance_rank_correlation.csv
  ig_summary.csv, attention.csv, gnnexplainer.csv
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "analysis", "quantile")
MODELS = ["rf", "mlp", "pprgo", "clustergcn", "graphsage", "gatv2"]


def seed_files(tag, model):
    return sorted(
        glob.glob(os.path.join(ROOT, "results", "kaggle", "*", "results", "elliptic", tag, model, "seed*.json"))
    )


def load_analysis(model):
    runs = [json.load(open(f))["analysis"] for f in seed_files("analysis", model)]
    # feature noise was re-run in rank space (tag analysis_noise): it replaces the first, raw-std version
    noise = [json.load(open(f))["analysis"].get("noise") for f in seed_files("analysis_noise", model)]
    for r in runs:
        if "robustness" in r:
            for k in [k for k in r["robustness"] if k.startswith("noise_")]:
                del r["robustness"][k]
    for r, nz in zip(runs, noise):
        if nz and "error" not in nz:
            r.setdefault("robustness", {"clean": nz["clean"]}).update({k: v for k, v in nz.items() if k != "clean"})
    return runs


def feat_name(j, n_local):
    return f"local_{j + 1}" if j < n_local else f"agg_{j - n_local + 1}"


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.set_option("display.width", 220, "display.max_columns", 40, "display.precision", 3)
    A = {m: load_analysis(m) for m in MODELS}
    A = {m: v for m, v in A.items() if v}
    print("models with analysis runs:", {m: len(v) for m, v in A.items()})

    # ---- robustness (test time) ------------------------------------------
    rows = []
    for m, runs in A.items():
        rs = [r["robustness"] for r in runs if "robustness" in r and "error" not in r["robustness"]]
        if not rs:
            continue
        for pert in rs[0]:
            for metric in ("pr_auc", "illicit_f1", "illicit_recall", "fpr", "post_pr_auc"):
                v = [r[pert][metric] for r in rs]
                rows.append({"model": m, "perturbation": pert, "metric": metric, "mean": np.mean(v), "std": np.std(v)})
    rob = pd.DataFrame(rows)
    rob.to_csv(os.path.join(OUT, "robustness_test_time.csv"), index=False)
    for metric in ("pr_auc", "illicit_f1"):
        piv = rob[rob.metric == metric].pivot(index="perturbation", columns="model", values="mean")
        order = [
            p
            for p in ["clean"]
            + [f"noise_{s}" for s in (0.1, 0.25, 0.5, 1.0)]
            + [f"edge_drop_{p}" for p in (0.1, 0.25, 0.5, 0.75, 1.0)]
            + [f"edge_add_{f}" for f in (0.1, 0.5, 1.0)]
            + [f"camouflage_{k}" for k in (1, 3, 5)]
            + [f"framing_{k}" for k in (1, 3, 5)]
            if p in piv.index
        ]
        print(f"\n== test-time robustness: {metric}\n", piv.loc[order, [m for m in MODELS if m in piv]].to_string())
    for pert, metric in (("camouflage", "illicit_recall"), ("framing", "fpr")):
        sub = rob[(rob.metric == metric) & (rob.perturbation.str.startswith(pert) | (rob.perturbation == "clean"))]
        if len(sub):
            print(
                f"\n== {pert}: {metric}\n", sub.pivot(index="perturbation", columns="model", values="mean").to_string()
            )

    # ---- robustness (train and test) -------------------------------------
    rows = []
    for m in MODELS:
        for tag in (
            ["final"]
            + [f"rob_train_edge_drop_{p}" for p in (0.25, 0.5, 0.75)]
            + [f"rob_train_edge_add_{f}" for f in (0.5, 1.0)]
        ):
            fs = seed_files(tag, m)
            if tag == "final":  # the quantile final
                fs = [f for f in fs if json.load(open(f))["config"].get("feature_transform") == "quantile"]
            if not fs:
                continue
            res = [json.load(open(f)) for f in fs]
            rows.append(
                {
                    "model": m,
                    "setting": tag.replace("rob_train_", ""),
                    "seeds": len(res),
                    "test_f1": np.mean([r["test"]["illicit_f1"] for r in res]),
                    "test_pr_auc": np.mean([r["test"]["pr_auc"] for r in res]),
                }
            )
    rt = pd.DataFrame(rows)
    if len(rt):
        rt.to_csv(os.path.join(OUT, "robustness_train_test.csv"), index=False)
        print(
            "\n== train-and-test edge perturbation (retrained on the perturbed graph)\n",
            rt.pivot(index="setting", columns="model", values="test_pr_auc").to_string(),
        )
        print(rt.pivot(index="setting", columns="model", values="test_f1").to_string())

    # ---- importance --------------------------------------------------------
    rows, per_feature = [], {}
    n_local = None
    for m, runs in A.items():
        imps = [r["importance"] for r in runs if "importance" in r and "error" not in r["importance"]]
        if not imps:
            continue
        n_local = runs[0]["n_local"]
        for g in imps[0]["groups"]:
            rows.append(
                {
                    "model": m,
                    "group": g,
                    "pr_auc_drop": np.mean([i["groups"][g]["pr_auc_drop"] for i in imps]),
                    "f1_drop": np.mean([i["groups"][g]["f1_drop"] for i in imps]),
                }
            )
        per_feature[f"{m} perm"] = np.mean([i["feature_pr_auc_drop"] for i in imps], 0)
        if "mdi_importance" in runs[0]:
            per_feature["rf MDI"] = np.mean([r["mdi_importance"] for r in runs], 0)
        igs = [r["ig"] for r in runs if "ig" in r and "error" not in r["ig"]]
        if igs:
            per_feature[f"{m} IG"] = np.mean([i["illicit_self_abs"] for i in igs], 0)
    if rows:
        gi = pd.DataFrame(rows)
        gi.to_csv(os.path.join(OUT, "importance_groups.csv"), index=False)
        print(
            "\n== permutation importance by feature group (drop when the group is shuffled in 35-49)\n",
            gi.pivot(index="group", columns="model", values="pr_auc_drop").to_string(),
        )
        print(gi.pivot(index="group", columns="model", values="f1_drop").to_string())
    if per_feature:
        pf = pd.DataFrame(
            per_feature, index=[feat_name(j, n_local) for j in range(len(next(iter(per_feature.values()))))]
        )
        corr = pf.corr(method="spearman")
        corr.to_csv(os.path.join(OUT, "importance_rank_correlation.csv"))
        print("\n== Spearman rank correlation of per-feature importance\n", corr.to_string())
        top = {c: list(pf[c].sort_values(ascending=False).index[:10]) for c in pf}
        pd.DataFrame(top).to_csv(os.path.join(OUT, "importance_top_features.csv"), index=False)
        print("\n== top-10 features\n", pd.DataFrame(top).to_string())
        print("\nshare of importance mass on local features (top-20 features that are local):")
        for c in pf:
            v = pf[c].clip(lower=0)
            print(
                f"  {c:<18} local mass {v.iloc[:n_local].sum() / v.sum():.2f}   local in top-20: "
                f"{sum(i.startswith('local') for i in pf[c].sort_values(ascending=False).index[:20])}/20"
            )

    # ---- integrated gradients ---------------------------------------------
    rows = []
    for m, runs in A.items():
        df = (
            pd.concat(
                [
                    pd.DataFrame(r["ig"]["rows"]).assign(seed=s)
                    for s, r in enumerate(runs)
                    if "ig" in r and "rows" in r["ig"]
                ],
                ignore_index=True,
            )
            if any("ig" in r for r in runs)
            else None
        )
        if df is None or df.empty:
            continue
        df["class"] = np.where(df.y == 1, "illicit", "licit")
        df["has_illicit_nbr"] = df.n_illicit_nbr > 0
        for keys, g in df.groupby(["class", "has_illicit_nbr"]):
            rows.append(
                {
                    "model": m,
                    "class": keys[0],
                    "has_illicit_nbr_in_field": keys[1],
                    "n": len(g) // max(df.seed.nunique(), 1),
                    **{
                        c: g[c].mean()
                        for c in (
                            "self_share",
                            "hop1_share",
                            "illicit_nbr_share",
                            "licit_nbr_share",
                            "unknown_nbr_share",
                            "self_local_share",
                            "all_local_share",
                        )
                    },
                    "completeness_err_median": g.completeness_err.abs().median(),
                    "receptive_field_median": g.receptive_field.median(),
                }
            )
    if rows:
        ig = pd.DataFrame(rows)
        ig.to_csv(os.path.join(OUT, "ig_summary.csv"), index=False)
        print("\n== integrated gradients: where the attribution goes\n", ig.to_string(index=False))

    # ---- GATv2 attention ---------------------------------------------------
    if "gatv2" in A:
        rows = []
        for s, r in enumerate(A["gatv2"]):
            if "attention" not in r or "error" in r["attention"]:
                continue
            for layer, d in r["attention"].items():
                for cls, v in d.items():
                    rows.append({"seed": s, "layer": layer, "class": cls, **v})
        if rows:
            at = pd.DataFrame(rows).drop(columns="seed").groupby(["layer", "class"]).mean()
            at.to_csv(os.path.join(OUT, "attention.csv"))
            print(
                "\n== GATv2 attention (head-averaged; *_uniform = what equal attention would give)\n", at.T.to_string()
            )

    # ---- GNNExplainer -------------------------------------------------------
    rows = []
    for m, runs in A.items():
        for s, r in enumerate(runs):
            g = r.get("gnnexplainer")
            if not g or "rows" not in g:
                if g and "error" in g:
                    print(f"gnnexplainer error {m}: {g['error']}")
                continue
            for row in g["rows"]:
                rows.append({"model": m, "seed": s, **row})
    if rows:
        gx = pd.DataFrame(rows)
        summ = gx.drop(columns=["seed", "node"]).groupby("model").mean()
        summ.to_csv(os.path.join(OUT, "gnnexplainer.csv"))
        print("\n== GNNExplainer on illicit test nodes (mean masks)\n", summ.to_string())

    # errors
    for m, runs in A.items():
        for r in runs:
            for k, v in r.items():
                if isinstance(v, dict) and "error" in v:
                    print(f"ERROR {m}/{k}: {v['error']}")

    # ---- plot ---------------------------------------------------------------
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    if not len(rob):
        return
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    specs = [
        ("noise", (0.1, 0.25, 0.5, 1.0), "pr_auc", "feature noise sigma (rank space)"),
        ("edge_drop", (0.1, 0.25, 0.5, 0.75, 1.0), "pr_auc", "share of edges dropped at test time"),
        ("camouflage", (1, 3, 5), "illicit_recall", "edges to licit nodes per illicit node"),
        ("framing", (1, 3, 5), "fpr", "edges to illicit nodes per licit node"),
    ]
    for ax, (pfx, levels, metric, xlabel) in zip(axes, specs):
        for m in MODELS:
            sub = rob[(rob.model == m) & (rob.metric == metric)].set_index("perturbation")["mean"]
            if "clean" not in sub or f"{pfx}_{levels[0]}" not in sub:
                continue
            ax.plot([0, *levels], [sub["clean"], *[sub[f"{pfx}_{l}"] for l in levels]], "o-", ms=3, label=m)
        ax.set_xlabel(xlabel)
        ax.set_ylabel({"pr_auc": "test PR-AUC", "illicit_recall": "illicit recall", "fpr": "licit FPR"}[metric])
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "robustness.png"), dpi=150)
    print("plot ->", os.path.join(OUT, "robustness.png"))


if __name__ == "__main__":
    main()
