"""Offline topology analyses on Elliptic (no training; uses saved predictions).

    python scripts/topology_analysis.py

1. Neighbourhood composition by period (train 1-29, val 30-34, test 35-42, post-shutdown 43-49):
   how often illicit / licit nodes have illicit, licit and unknown neighbours; edge homophily.
2. Error analysis by topology for the final models (seed-averaged probabilities, test 35-42):
   illicit recall and licit false-positive rate by degree, by number of illicit neighbours and by
   share of unlabelled neighbours; and where each GNN gains or loses against the MLP.
3. Post-shutdown (43-49): how the fixed and the retrained models score the illicit nodes,
   split by whether the node has any illicit neighbour.

Writes CSVs to results/analysis/topology_*.csv.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from gnnproj.data import load_base  # noqa: E402

PERIODS = {"train 1-29": (1, 29), "val 30-34": (30, 34), "test 35-42": (35, 42), "post 43-49": (43, 49)}
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import analyze_retrain as AR  # noqa: E402  (shares the run lookup and the per-setup final runs)

FINAL = AR.SETUPS["standard"]


def neighbour_table(base) -> pd.DataFrame:
    """Per node: undirected degree and counts of illicit / licit / unknown neighbours."""
    y = base["y"].numpy()
    n = len(y)
    src, dst = base["edge_index"].numpy()
    a = np.concatenate([src, dst])
    b = np.concatenate([dst, src])
    keep = a != b
    pairs = np.unique(np.stack([a[keep], b[keep]], 1), axis=0)  # deduplicated undirected adjacency
    a, b = pairs[:, 0], pairs[:, 1]
    df = pd.DataFrame(
        {
            "deg": np.bincount(a, minlength=n),
            "n_illicit": np.bincount(a, weights=(y[b] == 1), minlength=n).astype(int),
            "n_licit": np.bincount(a, weights=(y[b] == 0), minlength=n).astype(int),
            "n_unknown": np.bincount(a, weights=(y[b] == -1), minlength=n).astype(int),
        }
    )
    df["y"] = y
    df["timestep"] = base["timestep"].numpy()
    df["period"] = ""
    for name, (lo, hi) in PERIODS.items():
        df.loc[df.timestep.between(lo, hi), "period"] = name
    return df, (a, b)


def part1(df, pairs) -> pd.DataFrame:
    a, b = pairs
    y, period = df.y.to_numpy(), df.period.to_numpy()
    rows = []
    for name in PERIODS:
        for cls, label in ((1, "illicit"), (0, "licit")):
            d = df[(df.period == name) & (df.y == cls)]
            lab = d.n_illicit + d.n_licit
            rows.append(
                {
                    "period": name,
                    "class": label,
                    "nodes": len(d),
                    "mean_degree": d.deg.mean(),
                    "has_illicit_nbr": (d.n_illicit > 0).mean(),
                    "illicit_share_of_labelled_nbrs": (d.n_illicit / lab.where(lab > 0)).mean(),
                    "unknown_share_of_nbrs": (d.n_unknown / d.deg.where(d.deg > 0)).mean(),
                    "no_labelled_nbr": (lab == 0).mean(),
                }
            )
        m = (period[a] == name) & (y[a] >= 0) & (y[b] >= 0) & (a < b)
        same = (y[a][m] == y[b][m]).mean() if m.any() else np.nan
        p = (df[(df.period == name) & (df.y >= 0)].y == 1).mean()
        rows.append(
            {
                "period": name,
                "class": "edges",
                "nodes": int(m.sum()),
                "edge_homophily": same,
                "expected_if_random": p * p + (1 - p) * (1 - p),
                "illicit_rate": p,
            }
        )
    return pd.DataFrame(rows)


def run_dir(tag, model, cw, tr):
    dirs = AR.run_dirs(tag, model, cw, tr)
    return dirs[0] if dirs else None


def mean_prob(d) -> pd.Series:
    """Seed-averaged P(illicit) for the val/test nodes saved by a run."""
    probs = []
    for f in sorted(glob.glob(os.path.join(d, "seed*.npz"))):
        z = np.load(f)
        probs.append(pd.Series(z["prob"], index=z["node_idx"]))
    return pd.concat(probs, axis=1).mean(axis=1)


def retrained_prob(model, cw, tr) -> pd.Series | None:
    parts = []
    for t in range(35, 50):
        d = run_dir(f"retrain_t{t}", model, cw, tr)
        if d is None:
            return None
        p = mean_prob(d)
        parts.append(p)
    s = pd.concat(parts)
    return s[~s.index.duplicated()]


def bucket_metrics(d: pd.DataFrame, col: str, bins, labels) -> pd.DataFrame:
    d = d.assign(bucket=pd.cut(d[col], bins=bins, labels=labels, right=True))
    out = d.groupby("bucket", observed=True).apply(
        lambda g: pd.Series(
            {
                "illicit": int((g.y == 1).sum()),
                "licit": int((g.y == 0).sum()),
                "recall": ((g.pred == 1) & (g.y == 1)).sum() / max((g.y == 1).sum(), 1),
                "fpr": ((g.pred == 1) & (g.y == 0)).sum() / max((g.y == 0).sum(), 1),
            }
        ),
        include_groups=False,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default=os.path.join(ROOT, "data", "elliptic"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "analysis"))
    ap.add_argument("--setup", choices=sorted(AR.SETUPS), default="standard")
    a = ap.parse_args()
    global FINAL
    FINAL = AR.SETUPS[a.setup]
    if a.setup != "standard":
        a.out = os.path.join(a.out, a.setup)
    os.makedirs(a.out, exist_ok=True)
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.precision", 3)

    base = load_base("elliptic", a.data_root)
    df, pairs = neighbour_table(base)

    # ---- 1. neighbourhood composition -------------------------------------
    t1 = part1(df, pairs)
    t1.to_csv(os.path.join(a.out, "topology_neighbourhoods.csv"), index=False)
    print("== 1. neighbourhood composition by period\n", t1.to_string(index=False), "\n")

    # ---- 2. errors by topology, test 35-42 ---------------------------------
    test = df[df.period == "test 35-42"].query("y >= 0").copy()
    test["unknown_share"] = test.n_unknown / test.deg.where(test.deg > 0, 1)
    preds = {}
    for model, (tag, cw, tr) in FINAL.items():
        d = run_dir(tag, model, cw, tr)
        if d:
            preds[model] = mean_prob(d)
    rows = []
    for model, p in preds.items():
        t = test.assign(pred=(p.reindex(test.index).to_numpy() >= 0.5).astype(int))
        for col, bins, labels in (
            ("deg", [0, 1, 2, 5, 10**6], ["1", "2", "3-5", "6+"]),
            ("n_illicit", [-1, 0, 10**6], ["0 illicit nbrs", ">=1 illicit nbr"]),
            ("unknown_share", [-0.01, 0.5, 0.99, 1.0], ["<=50% unknown", "50-99% unknown", "all unknown"]),
        ):
            bm = bucket_metrics(t, col, bins, labels)
            for bucket, r in bm.iterrows():
                rows.append({"model": model, "split_by": col, "bucket": bucket, **r.to_dict()})
    t2 = pd.DataFrame(rows)
    t2.to_csv(os.path.join(a.out, "topology_errors_35_42.csv"), index=False)
    print("== 2. illicit recall / licit FPR by topology (test 35-42, threshold 0.5, seed-averaged)")
    for col in ("deg", "n_illicit", "unknown_share"):
        sub = t2[t2.split_by == col]
        piv = sub.pivot(index="bucket", columns="model", values="recall")[list(preds)]
        cnt = sub.drop_duplicates("bucket").set_index("bucket")[["illicit", "licit"]]
        print(f"-- recall by {col}\n", cnt.join(piv).to_string())
        print(
            f"-- FPR by {col}\n",
            sub.pivot(index="bucket", columns="model", values="fpr")[list(preds)].to_string(),
            "\n",
        )

    # gains / losses vs MLP on illicit nodes
    if "mlp" in preds:
        ill = test[test.y == 1]
        mlp_hit = preds["mlp"].reindex(ill.index) >= 0.5
        print(
            "-- illicit nodes (35-42): caught by model but not MLP / by MLP but not model, split by illicit neighbours"
        )
        for model in [m for m in preds if m != "mlp"]:
            hit = preds[model].reindex(ill.index) >= 0.5
            for has, g in ill.groupby(ill.n_illicit > 0):
                idx = g.index
                print(
                    f"   {model:<11} {'>=1 illicit nbr' if has else '0 illicit nbrs':<16} n={len(idx):4d}  "
                    f"gain={int((hit[idx] & ~mlp_hit[idx]).sum()):4d}  loss={int((~hit[idx] & mlp_hit[idx]).sum()):4d}"
                )
        print()

    # ---- 3. post-shutdown scores ------------------------------------------
    from sklearn.metrics import roc_auc_score

    post = df[(df.period == "post 43-49") & (df.y >= 0)]
    print(
        f"== 3. post-shutdown (43-49): {int((post.y == 1).sum())} illicit / {len(post)} labelled;"
        f" per timestep illicit: {post[post.y == 1].groupby('timestep').size().to_dict()}"
    )
    rows = []
    for model, (tag, cw, tr) in FINAL.items():
        for setting, p in (("fixed", preds.get(model)), ("retrained", retrained_prob(model, cw, tr))):
            if p is None:
                continue
            s = p.reindex(post.index)
            ok = s.notna()
            yy, ss = post.y[ok], s[ok]
            ill = post[ok & (post.y == 1)]
            # rank of each illicit node among the labelled nodes of its own timestep (1 = top)
            pct = pd.concat(
                [ss[post.timestep[ok] == t].rank(pct=True, ascending=False) for t in post.timestep.unique()]
            )
            r = {
                "model": model,
                "setting": setting,
                "roc_auc": roc_auc_score(yy, ss),
                "illicit_mean_score": ss[yy == 1].mean(),
                "licit_mean_score": ss[yy == 0].mean(),
                "illicit_median_rank_pct": pct[ill.index].median(),
            }
            for has, g in ill.groupby(ill.n_illicit > 0):
                key = "with_illicit_nbr" if has else "no_illicit_nbr"
                r[f"n_{key}"] = len(g)
                r[f"rank_pct_{key}"] = pct[g.index].median()
            rows.append(r)
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(a.out, "topology_post_shutdown.csv"), index=False)
    print(t3.to_string(index=False))
    print("\n(rank_pct: median percentile rank of illicit nodes within their timestep; 0.05 = top 5%)")


if __name__ == "__main__":
    main()
