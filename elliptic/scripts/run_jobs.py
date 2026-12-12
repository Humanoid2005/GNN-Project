"""Run every command of one or more job files locally.

    python scripts/run_jobs.py jobs/elliptic_deep_gpu1.txt [more job files]

A job file holds one set of `gnnproj.run` arguments per line ('#' lines are comments).
Results go to results/runs/<job name>/, where the analysis scripts look for them.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for path in sys.argv[1:]:
        job = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(ROOT, "results", "runs", job)
        with open(path) as f:
            commands = [line.strip() for line in f if line.strip() and not line.lstrip().startswith("#")]
        for i, cmd in enumerate(commands, 1):
            print(f"[{job} {i}/{len(commands)}] {cmd}", flush=True)
            subprocess.run(
                [sys.executable, "-m", "gnnproj.run", *shlex.split(cmd), "--out_dir", out],
                cwd=os.path.join(ROOT, "src"),
                check=True,
            )


if __name__ == "__main__":
    main()
