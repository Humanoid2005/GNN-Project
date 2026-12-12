"""Charts for the Milestone 3 presentation (PNG, so they paste cleanly into Canva).

python scripts/slide_charts.py      ->  results/figures/*.png
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
Q = os.path.join(ROOT, "results", "analysis", "quantile")
OUT = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID = "#191919", "#666666", "#e3e5e8"
ILLICIT, LICIT = "#ec4647", "#b8bec6"
COL = {
    "RF": "#4a4a4a",
    "MLP": "#f2a600",
    "PPRGo": "#257de0",
    "Cluster-GCN": "#f47230",
    "GraphSAGE": "#00b894",
    "GATv2": "#6a4ce2",
}
KEY = {
    "rf": "RF",
    "mlp": "MLP",
    "pprgo": "PPRGo",
    "clustergcn": "Cluster-GCN",
    "graphsage": "GraphSAGE",
    "gatv2": "GATv2",
}

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "Arial", "DejaVu Sans"],
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
    }
)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("->", name)


# 1. per-timestep labels ------------------------------------------------------
def timesteps():
    from gnnproj.data import load_base

    b = load_base("elliptic", os.path.join(ROOT, "data", "elliptic"))
    t, y = b["timestep"].numpy(), b["y"].numpy()
    ill = np.bincount(t[y == 1], minlength=50)[1:]
    lic = np.bincount(t[y == 0], minlength=50)[1:]
    ts = np.arange(1, 50)
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    for lo, hi, lab, c in (
        (0.5, 29.5, "train 1–29", "#f4f6f8"),
        (29.5, 34.5, "val", "#e9eef5"),
        (34.5, 49.5, "test 35–49", "#fbeeee"),
    ):
        ax.axvspan(lo, hi, color=c, lw=0, zorder=0)
        ax.text((lo + hi) / 2, 1.02, lab, transform=ax.get_xaxis_transform(), ha="center", fontsize=10, color=MUTED)
    ax.bar(ts, lic, color=LICIT, width=0.8, label="licit", zorder=2)
    ax.bar(ts, ill, bottom=lic, color=ILLICIT, width=0.8, label="illicit", zorder=2)
    ax.axvline(42.5, color=INK, lw=1.2, ls="--", zorder=3)
    ax.text(42.8, max(ill + lic) * 0.93, "dark-market\nshutdown (t=43)", fontsize=10, va="top")
    ax.set_xlim(0.5, 49.5)
    ax.set_xlabel("timestep (~2 weeks apart)")
    ax.set_ylabel("labelled transactions")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 0.98))
    save(fig, "dataset_timesteps.png")

    # illicit share per timestep (for the shutdown)
    share = ill / (ill + lic)
    fig, ax = plt.subplots(figsize=(5, 2.6))
    ax.plot(ts, share * 100, color=ILLICIT, lw=2)
    ax.axvline(42.5, color=INK, lw=1, ls="--")
    ax.set_ylabel("% illicit")
    ax.set_xlabel("timestep")
    save(fig, "illicit_share.png")
    return b


# 2. heavy tails: raw vs quantile ----------------------------------------------
def heavy_tail(b):
    from sklearn.preprocessing import QuantileTransformer

    t = b["timestep"].numpy()
    x = b["x_local"][:, 1].numpy()  # local_2: continuous and heavy-tailed
    tr = x[t <= 29]
    z = (x - tr.mean()) / tr.std()
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200_000, random_state=0).fit(
        tr[:, None]
    )
    q = qt.transform(x[:, None])[:, 0]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.6))
    axes[0].hist(z, bins=120, color="#8a93a0")
    axes[0].set_title("local_2, standardised (what the nets saw)")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("value (std units)")
    axes[0].text(
        0.97,
        0.9,
        f"max = {z.max():.0f} std\n{(np.abs(z) < 0.5).mean():.0%} of nodes within ±0.5",
        transform=axes[0].transAxes,
        ha="right",
        va="top",
        fontsize=10,
    )
    axes[1].hist(q, bins=120, color=COL["PPRGo"])
    axes[1].set_title("quantile → normal")
    axes[1].set_xlabel("normal score")
    for ax in axes:
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("nodes")
    fig.tight_layout()
    save(fig, "heavy_tail.png")


# 3. PPRGo alpha mismatch -------------------------------------------------------
def alpha():
    a = [0.1, 0.25, 0.5]
    val, test = [0.908, 0.928, 0.938], [0.494, 0.448, 0.361]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(a, val, "o-", color=COL["PPRGo"], lw=2, ms=8, label="validation 30–34")
    ax.plot(a, test, "o-", color=ILLICIT, lw=2, ms=8, label="test 35–49")
    for xs, ys in ((a, val), (a, test)):
        for xx, yy in zip(xs, ys):
            ax.annotate(f"{yy:.2f}", (xx, yy), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10)
    ax.annotate(
        "val picks α=0.5", (0.5, 0.938), xytext=(0.2, 0.78), fontsize=10, arrowprops=dict(arrowstyle="->", color=MUTED)
    )
    ax.annotate(
        "test prefers α=0.1",
        (0.1, 0.494),
        xytext=(0.13, 0.62),
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color=MUTED),
    )
    ax.set_xticks(a, ["0.1\n(more graph)", "0.25", "0.5\n(more self)"])
    ax.set_xlabel("PPRGo teleport α")
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0.3, 1.02)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.56))
    save(fig, "pprgo_alpha.png")


# 4. ablation bars (standard-scaling era) ---------------------------------------
def abl_bars(name, items, final, color):
    labels, vals = zip(*items)
    fig, ax = plt.subplots(figsize=(5.4, 0.42 * len(items) + 0.9))
    y = np.arange(len(items))[::-1]
    ax.barh(y, vals, color=[color if v >= 0 else "#9aa3ad" for v in vals], height=0.62)
    for yy, v in zip(y, vals):
        ax.text(
            v + (0.006 if v >= 0 else -0.006),
            yy,
            f"{v:+.3f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=10,
        )
    ax.set_yticks(y, labels)
    ax.axvline(0, color=INK, lw=1)
    lo = min(vals) - 0.07
    ax.set_xlim(lo, max(0.04, max(vals)) + 0.07)
    ax.set_xlabel(f"Δ test F1 vs final ({final:.3f})")
    ax.grid(axis="y", visible=False)
    save(fig, name)


# 5. benchmark before/after quantile ---------------------------------------------
def quantile_bars(metric="f1"):
    models = ["MLP", "PPRGo", "Cluster-GCN", "GraphSAGE", "GATv2"]
    if metric == "f1":
        before, after, rf, ylab = (
            [0.520, 0.563, 0.621, 0.630, np.nan],
            [0.767, 0.724, 0.762, 0.760, 0.760],
            0.779,
            "test illicit F1 (35–49)",
        )
    else:
        before, after, rf, ylab = (
            [0.352, 0.521, 0.609, 0.611, np.nan],
            [0.790, 0.787, 0.789, 0.797, 0.794],
            0.770,
            "test PR-AUC (35–49)",
        )
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - 0.2, before, 0.38, color="#c9ced5", label="standard scaling")
    ax.bar(x + 0.2, after, 0.38, color=[COL[m] for m in models], label="quantile")
    for i, (b, a) in enumerate(zip(before, after)):
        if not np.isnan(b):
            ax.text(i - 0.2, b + 0.01, f"{b:.2f}", ha="center", fontsize=10, color=MUTED)
        ax.text(i + 0.2, a - 0.07, f"{a:.2f}", ha="center", fontsize=10, fontweight="bold", color="white")
    ax.axhline(rf, color=COL["RF"], ls="--", lw=1.3)
    ax.text(-0.45, rf + 0.015, f"RF {rf:.3f}", ha="left", fontsize=10, color=COL["RF"])
    ax.set_xticks(x, models)
    ax.set_ylabel(ylab)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.12, 1.0))
    ax.grid(axis="x", visible=False)
    save(fig, f"quantile_before_after{'' if metric == 'f1' else '_prauc'}.png")


# 6. ablation heatmap (quantile finals) ------------------------------------------
def heatmap():
    from matplotlib.colors import TwoSlopeNorm

    cols = ["RF", "MLP", "PPRGo", "Cluster-GCN", "GraphSAGE", "GATv2"]
    rows = {
        "Standard scaling\n(instead of quantile)": [np.nan, -0.237, -0.189, -0.155, -0.143, -0.151],
        "No graph": [np.nan, np.nan, -0.057, -0.065, -0.040, -0.031],
        "Shuffled edges": [np.nan, np.nan, -0.063, -0.049, -0.040, -0.046],
        "One layer / hop": [np.nan, -0.217, -0.105, -0.200, -0.217, -0.222],
        "Local features only\n(quantile)": [-0.036, -0.042, -0.158, -0.003, -0.005, -0.020],
        "Local features only\n(old, standard scaling)": [-0.036, 0.108, 0.107, 0.032, 0.018, np.nan],
        "Class weights flipped": [np.nan, -0.082, 0.045, -0.057, -0.051, -0.043],
        "Own-node path removed": [np.nan, np.nan, -0.257, -0.047, -0.104, -0.045],
    }
    M = np.array(list(rows.values()))
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    cmap = matplotlib.colormaps["RdBu"]
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, norm=TwoSlopeNorm(0, -0.26, 0.26), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(
                j,
                i,
                "—" if np.isnan(v) else f"{v:+.2f}",
                ha="center",
                va="center",
                fontsize=10.5,
                color=MUTED if np.isnan(v) else ("white" if abs(v) > 0.15 else INK),
            )
    ax.set_xticks(range(len(cols)), cols)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), list(rows))
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Δ test F1")
    cb.outline.set_visible(False)
    save(fig, "ablation_heatmap.png")


# 7. t-SNE crop -----------------------------------------------------------------
def tsne_crop():
    im = Image.open(os.path.join(Q, "tsne.png"))
    W, H = im.size
    top, bot = int(H * 0.045), H
    ph = (bot - top) // 2
    pw = W // 3
    a = im.crop((0, top, pw, top + ph))
    b = im.crop((pw, top + ph, 2 * pw, bot))
    out = Image.new("RGB", (pw * 2, ph), "white")
    out.paste(a, (0, 0))
    out.paste(b, (pw, 0))
    out.save(os.path.join(OUT, "tsne_input_graphsage.png"))
    print("-> tsne_input_graphsage.png")


# 8. retraining per timestep ----------------------------------------------------
def retrain():
    d = pd.read_csv(os.path.join(Q, "retrain_per_timestep.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    style = {
        "fixed": ("trained once on 1–29", "#9aa3ad", "--"),
        "fixed_1_34": ("trained once on 1–34", "#5b6472", ":"),
        "retrained": ("retrained on 1..t−1", None, "-"),
    }
    for ax, m in zip(axes, ["rf", "graphsage", "gatv2"]):
        for s, (lab, c, ls) in style.items():
            g = d[(d.model == m) & (d.setting == s)]
            ax.plot(g.timestep, g.f1, ls, color=c or COL[KEY[m]], lw=2.2 if s == "retrained" else 1.6, label=lab)
        ax.axvline(42.5, color=INK, lw=1, ls="--")
        ax.set_title(KEY[m])
        ax.set_xlabel("test timestep")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("illicit F1 (threshold 0.5)")
    h, l = axes[0].get_legend_handles_labels()
    for hh in h:
        hh.set_color("#4a4a4a") if hh.get_linestyle() == "-" else None
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "retrain_per_timestep.png")


# 9. precision / recall by topology --------------------------------------------
def precision():
    d = pd.read_csv(os.path.join(Q, "topology_errors_35_42.csv"))
    deg = d[d.split_by == "deg"]
    fpr = deg.groupby("model").apply(lambda g: (g.fpr * g.licit).sum() / g.licit.sum(), include_groups=False)
    order = ["rf", "mlp", "pprgo", "clustergcn", "graphsage", "gatv2"]
    nb = d[d.split_by == "n_illicit"].set_index(["model", "bucket"]).recall
    rec = (
        d[d.split_by == "n_illicit"]
        .groupby("model")
        .apply(lambda g: (g.recall * g.illicit).sum() / g.illicit.sum(), include_groups=False)
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
    ax = axes[1]
    rv = [rec[m] for m in order]
    ax.bar(range(6), rv, color=[COL[KEY[m]] for m in order], width=0.62)
    for i, v in enumerate(rv):
        ax.text(i, v + 0.015, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_xticks(range(6), [KEY[m] for m in order], rotation=20)
    ax.set_ylim(0, 1.0)
    ax.set_title("Illicit caught: recall (test 35–42)")
    ax.set_ylabel("share of illicit flagged")
    ax.grid(axis="x", visible=False)
    ax = axes[0]
    vals = [fpr[m] * 100 for m in order]
    ax.bar(range(6), vals, color=[COL[KEY[m]] for m in order], width=0.62)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.04, f"{v:.2f}%", ha="center", fontsize=10)
    ax.set_xticks(range(6), [KEY[m] for m in order], rotation=20)
    ax.set_title("False alarms: licit FPR (test 35–42)")
    ax.set_ylabel("% of licit flagged")
    ax.grid(axis="x", visible=False)
    ax = axes[2]
    x = np.arange(6)
    a = [nb[(m, "0 illicit nbrs")] for m in order]
    b = [nb[(m, ">=1 illicit nbr")] for m in order]
    ax.bar(x - 0.2, a, 0.38, color="#c9ced5", label="no illicit neighbour (703)")
    ax.bar(x + 0.2, b, 0.38, color=[COL[KEY[m]] for m in order], label="≥1 illicit neighbour (211)")
    for i in range(6):
        ax.text(i + 0.2, b[i] + 0.02, f"{b[i]:.2f}", ha="center", fontsize=9.5)
        ax.text(i - 0.2, a[i] + 0.02, f"{a[i]:.2f}", ha="center", fontsize=9.5, color=MUTED)
    ax.set_xticks(x, [KEY[m] for m in order], rotation=20)
    ax.set_ylim(0, 1.12)
    ax.set_title("Illicit recall, by neighbourhood")
    ax.legend(loc="upper center", ncol=2, fontsize=9.5, bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "precision_recall_topology.png")


# 10. robustness ------------------------------------------------------------------
def robustness():
    r = pd.read_csv(os.path.join(Q, "robustness_test_time.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    ax = axes[0]
    lv = [0, 0.1, 0.25, 0.5, 1.0]
    for m in ["rf", "mlp", "pprgo", "clustergcn", "graphsage", "gatv2"]:
        s_ = r[(r.model == m) & (r.metric == "illicit_f1")].set_index("perturbation")["mean"]
        ys = [s_["clean"]] + [s_[f"noise_{v}"] for v in lv[1:]]
        ax.plot(lv, ys, "o-", color=COL[KEY[m]], lw=2, ms=5)
        ax.text(
            1.03,
            {"graphsage": 0.728, "gatv2": 0.703, "clustergcn": 0.676, "mlp": 0.632, "pprgo": 0.592, "rf": 0.093}[m],
            KEY[m],
            fontsize=9.5,
            va="center",
        )
    ax.set_xlim(-0.03, 1.38)
    ax.set_xlabel("feature noise σ (rank space)")
    ax.set_ylabel("test illicit F1")
    ax.set_title("Noisy features")
    ks = [0, 1, 3, 5]
    for ax, metric, pfx, lab, pos, ttl, xl in (
        (
            axes[1],
            "illicit_recall",
            "camouflage",
            "illicit recall",
            {"pprgo": 0.722, "graphsage": 0.704, "gatv2": 0.682, "clustergcn": 0.657},
            "Camouflage: illicit nodes linked to licit ones",
            "planted edges to licit nodes, per illicit node",
        ),
        (
            axes[2],
            "fpr",
            "framing",
            "% licit flagged (FPR)",
            None,
            "Framing: licit nodes linked to illicit ones",
            "planted edges to illicit nodes, per licit node",
        ),
    ):
        for m in ["pprgo", "clustergcn", "graphsage", "gatv2"]:
            s_ = r[(r.model == m) & (r.metric == metric)].set_index("perturbation")["mean"]
            k = 100 if metric == "fpr" else 1
            ys = [s_["clean"] * k] + [s_[f"{pfx}_{j}"] * k for j in ks[1:]]
            ax.plot(ks, ys, "o-", color=COL[KEY[m]], lw=2, ms=5)
            y = pos[m] if pos else {"pprgo": ys[-1], "gatv2": 2.2, "graphsage": 1.3, "clustergcn": 0.35}[m]
            ax.text(5.15, y, KEY[m], fontsize=9.5, va="center")
        ax.set_xlim(-0.2, 7.0)
        ax.set_xlabel(xl)
        ax.set_ylabel(lab)
        ax.set_title(ttl)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "robustness_noise_framing.png")


if __name__ == "__main__":
    b = timesteps()
    heavy_tail(b)
    alpha()
    abl_bars(
        "abl_pprgo.png",
        [
            ("Uniform neighbour weights", -0.175),
            ("α = 0.05 (looks far)", -0.100),
            ("Shuffled edges", -0.080),
            ("No graph (= MLP)", -0.045),
            ("Class weights on", -0.025),
            ("Keep 64 neighbours", -0.017),
            ("Local features only", 0.108),
        ],
        0.563,
        COL["PPRGo"],
    )
    abl_bars(
        "abl_clustergcn.png",
        [
            ("One layer", -0.239),
            ("Shuffled edges", -0.124),
            ("Plain GCN layer (no self-weight)", -0.112),
            ("Random partition", -0.099),
            ("No graph", -0.070),
            ("1 cluster per batch", -0.028),
            ("Diagonal enhancement λ=1", -0.009),
            ("Four layers", 0.011),
        ],
        0.621,
        COL["Cluster-GCN"],
    )
    abl_bars(
        "abl_graphsage.png",
        [
            ("One layer", -0.275),
            ("No root (self) weight", -0.215),
            ("Shuffled edges", -0.155),
            ("No graph", -0.079),
            ("Four layers", -0.032),
            ("Max aggregation", -0.028),
            ("No sampling (full batch)", -0.022),
            ("Sample 5+5 neighbours", 0.007),
        ],
        0.630,
        COL["GraphSAGE"],
    )
    quantile_bars("f1")
    quantile_bars("pr_auc")
    heatmap()
    tsne_crop()
    retrain()
    precision()
    robustness()
