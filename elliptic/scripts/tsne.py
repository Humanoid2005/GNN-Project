"""t-SNE of the final models' penultimate embeddings on the test nodes (35-49), quantile setup.

    python scripts/tsne.py

Uses the saved seed-0 embeddings of each final run (no training). The first panel is the
input features themselves (what RF and the MLP see), as a reference. Points: every illicit
test node plus a random sample of licit ones; coloured by class, with post-shutdown (43-49)
nodes marked separately.

Also measures, in the full embedding space (not the 2-D map), how well the classes separate:
  knn_illicit_purity    share of an illicit node's 10 nearest neighbours that are illicit
  post_to_pre_illicit   for post-shutdown illicit nodes, share of their 10 neighbours among
                        *pre-shutdown* test nodes that are illicit (do new illicit nodes sit
                        near old ones?)
Writes results/analysis/quantile/tsne.png and tsne_separation.csv.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import analyze_retrain as AR  # noqa: E402

SHUTDOWN = 43
MODELS = ["mlp", "pprgo", "clustergcn", "graphsage", "gatv2"]


def knn_stats(emb, y, ts, k=10):
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k + 1).fit(emb)
    _, ind = nn.kneighbors(emb[y == 1])
    purity = (y[ind[:, 1:]] == 1).mean()
    pre = ts < SHUTDOWN
    post_ill = (y == 1) & ~pre
    nn_pre = NearestNeighbors(n_neighbors=k).fit(emb[pre])
    _, ind2 = nn_pre.kneighbors(emb[post_ill])
    return float(purity), float((y[pre][ind2] == 1).mean()), float((y[pre] == 1).mean())


def main():
    from sklearn.manifold import TSNE

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = os.path.join(ROOT, "results", "analysis", "quantile")
    os.makedirs(out_dir, exist_ok=True)
    setup = AR.SETUPS["quantile"]
    panels = {}
    for m in MODELS:
        tag, cw, tr = setup[m]
        dirs = AR.run_dirs(tag, m, cw, tr)
        if not dirs:
            print("no final run for", m)
            continue
        z = np.load(os.path.join(dirs[0], "seed0.npz"))
        test = z["split"] == "test"
        panels[m] = (z["embedding"][test], z["y"][test], z["timestep"][test], z["node_idx"][test])

    # input features reference (quantile-transformed, as the neural models see them)
    from gnnproj.config import Config
    from gnnproj.data import build_graph, load_base

    any_idx = next(iter(panels.values()))[3]
    data = build_graph(
        load_base("elliptic", os.path.join(ROOT, "data", "elliptic")), Config(feature_transform="quantile")
    )
    first = next(iter(panels.values()))
    panels = {"input features": (data.x[any_idx].numpy(), first[1], first[2], any_idx), **panels}

    rng = np.random.default_rng(0)
    y_all = first[1]
    keep = np.concatenate([np.where(y_all == 1)[0], rng.choice(np.where(y_all == 0)[0], 4000, replace=False)])
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, (name, (emb, y, ts, idx)) in zip(axes.flat, panels.items()):
        assert (idx == any_idx).all()
        purity, post_pre, base_rate = knn_stats(emb, y, ts)
        rows.append(
            {
                "model": name,
                "dim": emb.shape[1],
                "knn_illicit_purity": purity,
                "post_to_pre_illicit": post_pre,
                "pre_illicit_rate": base_rate,
            }
        )
        e2 = TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(emb[keep])
        yk, tk = y[keep], ts[keep]
        ax.scatter(*e2[yk == 0].T, s=2, c="#9aa5b1", alpha=0.35, label="licit", rasterized=True)
        pre, post = (yk == 1) & (tk < SHUTDOWN), (yk == 1) & (tk >= SHUTDOWN)
        ax.scatter(*e2[pre].T, s=4, c="#d1495b", alpha=0.8, label="illicit 35-42", rasterized=True)
        ax.scatter(*e2[post].T, s=9, c="#edae49", marker="x", alpha=0.9, label="illicit 43-49", rasterized=True)
        ax.set_title(f"{name}  (10-NN illicit purity {purity:.2f})", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    axes.flat[0].legend(frameon=False, markerscale=3, fontsize=8, loc="lower left")
    fig.suptitle("t-SNE of test nodes 35-49 (all illicit + 4000 licit), seed-0 final models, quantile features")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tsne.png"), dpi=150)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "tsne_separation.csv"), index=False)
    print(df.to_string(index=False))
    print("->", os.path.join(out_dir, "tsne.png"))


if __name__ == "__main__":
    main()
