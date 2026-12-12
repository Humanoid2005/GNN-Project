"""Retraining experiment: for each test timestep t, train on timesteps 1..t-1 and test on t.

Simulates a deployed model that is retrained whenever new labels arrive, and
asks whether models recover after the dark-market shutdown (t >= 43) once they
have seen a few post-shutdown examples. No held-out window exists right before
t, so training runs a fixed number of epochs (taken from the final runs) and
keeps the final weights; val = t-1 is logged for monitoring only.

    python scripts/make_retrain_jobs.py pprgo --epochs 700 \\
        --base "--hidden 128 --dropout 0.5 --lr 0.01 --class_weight false" --kwargs '{"alpha":0.5,"topk":16}'
"""

import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--base", default="")
p.add_argument("--kwargs", default="{}")
p.add_argument("--epochs", type=int, default=700)
p.add_argument("--seeds", default="0 1 2")
p.add_argument("--first", type=int, default=35)
p.add_argument("--last", type=int, default=49)
p.add_argument("--jobs", type=int, default=3)
p.add_argument("--gpu", action="store_true")
p.add_argument("--suffix", default="", help="appended to job file names, e.g. _cw")
p.add_argument(
    "--prefix", default="retrain", help="run tag prefix; variants (e.g. retrain_nograph) must not reuse 'retrain'"
)
p.add_argument("--window", type=int, default=0, help="train only on the last W steps (t-W..t-1); 0 = all of 1..t-1")
a = p.parse_args()

commands = []
for t in range(a.first, a.last + 1):
    commands.append(
        f"--model {a.model} --tag {a.prefix}_t{t} --seeds {a.seeds} {a.base} "
        f"--train_start {max(1, t - a.window) if a.window else 1} --train_end {t - 1} --val_start {t - 1} --val_end {t - 1} --test_start {t} --test_end {t} "
        f"--early_stopping false --epochs {a.epochs} --eval_every 50 --model_kwargs '{a.kwargs}'"
    )
for j in range(a.jobs):
    path = os.path.join(ROOT, "jobs", f"elliptic_{a.model}_retrain{a.suffix}_j{j + 1}.txt")
    with open(path, "w") as f:
        f.write(
            f"# {a.model}: retraining experiment '{a.prefix}' (train {'last ' + str(a.window) + ' steps' if a.window else '1..t-1'}, test t), part {j + 1}/{a.jobs}\n"
        )
        f.write("# datasets: ellipticco/elliptic-data-set\n")
        f.write(f"# gpu: {'true' if a.gpu else 'false'}\n")
        f.write("\n".join(commands[j :: a.jobs]) + "\n")
    print(path, len(commands[j :: a.jobs]), "runs")
