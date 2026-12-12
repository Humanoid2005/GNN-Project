"""Retraining + rolling threshold: for test step t, pick the F1-maximising threshold on the
out-of-sample predictions for steps t-k..t-1 (each made by the model retrained just before it),
then apply it to t. Uses only data available at time t. Offline, from saved retrain predictions.

    python scripts/adaptive_threshold.py --window 3
"""

import argparse, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from gnnproj.metrics import best_threshold  # noqa: E402
import analyze_retrain as AR  # noqa: E402
from analyze_retrain import run_dirs, load_test  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--window", type=int, default=3)
ap.add_argument("--setup", choices=sorted(AR.SETUPS), default="standard")
a = ap.parse_args()
OUT = os.path.join(ROOT, "results", "analysis", *([a.setup] if a.setup != "standard" else []))
os.makedirs(OUT, exist_ok=True)
rows = []
for model, (_, cw, tr) in AR.SETUPS[a.setup].items():
    per_t = {}
    for t in range(35, 50):
        d = run_dirs(f"retrain_t{t}", model, cw, tr)
        if d:
            per_t[t] = load_test(d[0])
    if len(per_t) < 15:
        continue
    for seed in per_t[35]:
        ys, ps, ts, ths = [], [], [], []
        for t in range(35 + a.window, 50):
            hist = [per_t[s][seed] for s in range(t - a.window, t)]
            th = best_threshold(np.concatenate([h["y"] for h in hist]), np.concatenate([h["prob"] for h in hist]))
            p = per_t[t][seed]
            ys.append(p["y"])
            ps.append(p["prob"])
            ts.append(p["timestep"])
            ths.append(th)
        y, pr, ts = map(np.concatenate, (ys, ps, ts))
        thr = np.concatenate([np.full(len(v), th) for v, th in zip(ys, ths)])
        for name, m in (("pre (to 42)", ts < 43), ("post 43-49", ts >= 43)):
            pred = pr[m] >= thr[m]
            yy = y[m]
            f1 = lambda pd_: 2 * (pd_ & (yy == 1)).sum() / max(pd_.sum() + (yy == 1).sum(), 1)
            rows.append(
                {
                    "model": model,
                    "seed": seed,
                    "period": name,
                    "f1_at_0.5": f1(pr[m] >= 0.5),
                    "f1_rolling_threshold": f1(pred),
                    "mean_threshold": thr[m].mean(),
                }
            )
df = pd.DataFrame(rows).groupby(["model", "period"], sort=False).agg(["mean", "std"]).drop(columns="seed")
pd.set_option("display.width", 200, "display.precision", 3)
print(f"window = {a.window} previous timesteps (evaluated on t = {35 + a.window}..49)\n", df)
df.to_csv(os.path.join(OUT, f"adaptive_threshold_w{a.window}.csv"))
