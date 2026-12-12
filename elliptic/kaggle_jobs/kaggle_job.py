#!/usr/bin/env python3
"""Run experiment jobs on Kaggle.

A job file (jobs/*.txt) lists one `gnnproj.run` command per line:

    # datasets: ellipticco/elliptic-data-set      (optional, comma-separated Kaggle datasets)
    # gpu: true                                    (optional, default true)
    --model mlp --tag baseline
    --model rf  --tag baseline

Usage:
    python kaggle_jobs/kaggle_job.py push  jobs/elliptic_baselines.txt
    python kaggle_jobs/kaggle_job.py status elliptic_baselines
    python kaggle_jobs/kaggle_job.py wait   elliptic_baselines   # poll, then fetch
    python kaggle_jobs/kaggle_job.py fetch  elliptic_baselines   # -> results/kaggle/<job>/

The `gnnproj` package is zipped into the kernel script itself, so every Kaggle
version records exactly the code it ran.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "src", "gnnproj")
BUILD = os.path.join(ROOT, "build", "kaggle")
RESULTS = os.path.join(ROOT, "results", "kaggle")
USER = os.environ.get("KAGGLE_USERNAME", "skini501")
DEFAULT_DATASETS = ["ellipticco/elliptic-data-set"]


def slug(job: str) -> str:
    return "gnn-" + job.lower().replace("_", "-")


def kernel_ref(job: str) -> str:
    return f"{USER}/{slug(job)}"


def zip_package() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for dirpath, dirnames, files in os.walk(PKG):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for f in files:
                if f.endswith(".py"):
                    full = os.path.join(dirpath, f)
                    z.write(full, os.path.relpath(full, os.path.dirname(PKG)))
    return base64.b64encode(buf.getvalue()).decode()


def parse_job(path: str) -> tuple[list[str], list[str], bool]:
    commands, datasets, gpu = [], list(DEFAULT_DATASETS), True
    for line in open(path):
        line = line.strip()
        if line.startswith("# datasets:"):
            datasets = [d.strip() for d in line.split(":", 1)[1].split(",") if d.strip()]
        elif line.startswith("# gpu:"):
            gpu = line.split(":", 1)[1].strip().lower() == "true"
        elif line and not line.startswith("#"):
            commands.append(line)
    return commands, datasets, gpu


def validate(commands: list[str]) -> None:
    """Parse every command with the real argument parser (as the kernel will) before pushing."""
    import importlib.util
    import shlex

    spec = importlib.util.spec_from_file_location("gnnproj_config", os.path.join(PKG, "config.py"))
    config = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = config  # dataclasses look the module up here
    spec.loader.exec_module(config)
    for cmd in commands:
        try:
            config.parse_args(shlex.split(cmd))
        except SystemExit:
            sys.exit(f"invalid command (fix the job file): {cmd}")


def kaggle(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True)


def job_name(job_file: str) -> str:
    return os.path.splitext(os.path.basename(job_file))[0]


def cmd_push(args) -> None:
    ok, _ = push_job(args.job_file, args.name, args.build_only)
    if not ok:
        sys.exit(1)


def push_job(job_file: str, name: str | None = None, build_only: bool = False) -> tuple[bool, str]:
    job = name or job_name(job_file)
    commands, datasets, gpu = parse_job(job_file)
    if not commands:
        sys.exit(f"no commands in {job_file}")
    validate(commands)

    out = os.path.join(BUILD, job)
    os.makedirs(out, exist_ok=True)
    template = open(os.path.join(ROOT, "kaggle_jobs", "runner_template.py")).read()
    script = (
        template.replace("__JOB_NAME__", job)
        .replace("__BUILD_TIME__", datetime.now().isoformat(timespec="seconds"))
        .replace("__COMMANDS__", json.dumps(commands, indent=4))
        .replace("__CODE_ZIP_B64__", zip_package())
    )
    with open(os.path.join(out, "run.py"), "w") as f:
        f.write(script)
    meta = {
        "id": kernel_ref(job),
        "title": slug(job),
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": [],
    }
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    if build_only:
        print(f"built {out}/run.py ({len(commands)} commands); not pushed")
        return True, ""
    print(f"pushing {kernel_ref(job)}: {len(commands)} commands, gpu={gpu}, datasets={datasets}", flush=True)
    r = kaggle("kernels", "push", "-p", out)
    text = (r.stdout + r.stderr).strip()
    print(text, flush=True)
    return r.returncode == 0 and "error" not in text.lower(), text


def status(job: str) -> str:
    r = kaggle("kernels", "status", kernel_ref(job))
    text = (r.stdout + r.stderr).strip()
    for state in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if state in text.upper():
            return state
    return text


def cmd_status(args) -> None:
    print(status(args.job))


def cmd_fetch(args) -> None:
    out = os.path.join(RESULTS, args.job)
    os.makedirs(out, exist_ok=True)
    r = kaggle("kernels", "output", kernel_ref(args.job), "-p", out, "-o")
    print(r.stdout.strip()[-2000:], r.stderr.strip()[-2000:])
    print(f"-> {out}")


def cmd_wait(args) -> None:
    while True:
        s = status(args.job)
        print(f"[{datetime.now():%H:%M:%S}] {args.job}: {s}", flush=True)
        if s in ("COMPLETE", "ERROR", "CANCEL"):
            break
        time.sleep(args.interval)
    cmd_fetch(args)


def cmd_queue(args) -> None:
    """Push many jobs without exceeding Kaggle's concurrent-session limit, then fetch each when done."""
    for f in args.job_files:  # validate everything before pushing anything
        validate(parse_job(f)[0])
    pending, running, done = list(args.job_files), [], []
    while pending or running:
        while pending:
            ok, text = push_job(pending[0])
            if ok:
                running.append(job_name(pending.pop(0)))
            elif "maximum" in text.lower() and "session" in text.lower():
                break  # no free slot: wait for a running job to finish
            else:
                print(f"giving up on {pending.pop(0)}", flush=True)
        time.sleep(args.interval)
        for job in list(running):
            s = status(job)
            if s in ("COMPLETE", "ERROR", "CANCEL"):
                print(f"[{datetime.now():%H:%M:%S}] {job}: {s}", flush=True)
                args.job = job
                cmd_fetch(args)
                running.remove(job)
                done.append((job, s))
    print("\nall jobs finished:")
    for job, s in done:
        print(f"  {job}: {s}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("push")
    a.add_argument("job_file")
    a.add_argument("--name")
    a.set_defaults(fn=cmd_push)
    a.add_argument("--build-only", action="store_true", help="write the kernel folder without pushing")
    a = sub.add_parser("queue")
    a.add_argument("job_files", nargs="+")
    a.set_defaults(fn=cmd_queue)
    a.add_argument("--interval", type=int, default=180)
    for name, fn in (("status", cmd_status), ("fetch", cmd_fetch), ("wait", cmd_wait)):
        a = sub.add_parser(name)
        a.add_argument("job")
        a.set_defaults(fn=fn)
        a.add_argument("--interval", type=int, default=60)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
