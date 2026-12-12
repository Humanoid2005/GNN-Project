"""Write a tiny dataset in the exact Elliptic CSV format, for local smoke tests.

python scripts/make_synthetic_elliptic.py data/synthetic_elliptic
"""

import os
import sys

import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else "data/synthetic_elliptic"
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(0)

per_step, steps = 80, 49
n = per_step * steps
tx = rng.choice(np.arange(10**6, 10**9), size=n, replace=False)  # large ids, like the real data
t = np.repeat(np.arange(1, steps + 1), per_step)
illicit = rng.random(n) < 0.1
x = rng.normal(size=(n, 165)).astype(np.float32)
x[illicit, :5] += 1.5  # learnable signal

pd.DataFrame(np.column_stack([tx, t, x])).astype({0: np.int64, 1: np.int64}).to_csv(
    os.path.join(out, "elliptic_txs_features.csv"), header=False, index=False
)

src, dst = [], []
for s in range(steps):
    ids = np.arange(s * per_step, (s + 1) * per_step)
    for _ in range(per_step * 2):
        a, b = rng.choice(ids, 2, replace=False)
        src.append(tx[a])
        dst.append(tx[b])
pd.DataFrame({"txId1": src, "txId2": dst}).to_csv(os.path.join(out, "elliptic_txs_edgelist.csv"), index=False)

cls = np.where(illicit, "1", "2").astype(object)
cls[rng.random(n) < 0.7] = "unknown"
pd.DataFrame({"txId": tx, "class": cls}).to_csv(os.path.join(out, "elliptic_txs_classes.csv"), index=False)
print(f"wrote {n} nodes, {len(src)} edges to {out}")
