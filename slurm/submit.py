#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def project_gpus_in_use() -> int:
    out = subprocess.check_output(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j|%b|%T|%E"], text=True)
    total = 0
    for line in out.strip().splitlines():
        name, tres, state, dep = line.split("|")
        if not name.startswith("fw-"):
            continue
        if state == "PENDING" and dep not in ("", "(null)"):
            continue
        m = re.search(r"gpu(?::[a-z0-9]+)?:(\d+)", tres)
        if m:
            total += int(m.group(1))
    return total


def node_free_gpus(node: str = "cn001") -> int | None:
    try:
        out = subprocess.check_output(["scontrol", "show", "node", node], text=True)
    except Exception:
        return None
    cfg = re.search(r"CfgTRES=.*?gres/gpu=(\d+)", out)
    alloc = re.search(r"AllocTRES=.*?gres/gpu=(\d+)", out)
    if not cfg:
        return None
    return int(cfg.group(1)) - (int(alloc.group(1)) if alloc else 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--condition", required=True, help="condition name, or several separated by spaces")
    ap.add_argument("--time", default="02:00:00")
    ap.add_argument("--partition", default=None, help="default: short if time<=4h, medium if <=24h")
    ap.add_argument("--max-user-gpus", type=int, default=4)
    ap.add_argument("--tp", type=int, default=None)
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-queue", action="store_true", help="submit even if the node lacks free GPUs now")
    ap.add_argument("--bundle", action="store_true", help="run all --models sequentially in ONE job")
    ap.add_argument("--after", default=None,
                    help="start only after this job ends (afterany); the job inherits that lane's GPUs, so the "
                         "GPU-budget check is skipped. Use only when the new job needs <= the GPUs of the job it follows.")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    h, m, s = (int(x) for x in args.time.split(":")) if args.time.count(":") == 2 else (0, 0, 0)
    hours = h + m / 60
    partition = args.partition or ("short" if hours <= 4 else "medium")
    (ROOT / "outputs" / "slurm").mkdir(parents=True, exist_ok=True)
    in_use = 0 if args.dry_run else project_gpus_in_use()
    free = None if args.dry_run else node_free_gpus()
    print(f"project GPUs in use/pending: {in_use}; free GPUs on node: {free}")
    groups = [args.models] if args.bundle else [[k] for k in args.models]
    for group in groups:
        tps = {int(args.tp or cfg["models"][k]["tp"]) for k in group}
        if len(tps) != 1:
            raise SystemExit(f"bundled models need the same GPU count, got {tps}")
        key = "+".join(group) if len(group) > 1 else group[0]
        tp = tps.pop()
        if tp > 4:
            raise SystemExit(f"{key}: tensor parallel {tp} exceeds the 4-GPU project limit")
        if not args.after and in_use + tp > args.max_user_gpus:
            raise SystemExit(f"refusing to submit {key}: project would use {in_use + tp} GPUs (> {args.max_user_gpus})")
        if not args.after and free is not None and tp > free and not args.allow_queue:
            raise SystemExit(f"refusing to submit {key}: needs {tp} GPUs but only {free} free (use --allow-queue)")
        cpus = min(8 * tp, 32)
        mem = f"{min(96 * tp, 384)}G"
        short = key if len(group) == 1 else f"bundle{len(group)}"
        cond_tag = args.condition.replace(" ", "+")
        name = f"fw-{short}-{cond_tag}"
        env = f"ALL,MODEL_KEY={' '.join(group)},CONDITION={args.condition}"
        if args.extra_args:
            env += f",EXTRA_ARGS={args.extra_args}"
        dep = ["--dependency", f"afterany:{args.after}"] if args.after else []
        cmd = ["sbatch", *dep, "--job-name", name, "--partition", partition, "--time", args.time,
               f"--gres=gpu:h100:{tp}", "--cpus-per-task", str(cpus), "--mem", mem, "--export", env,
               str(ROOT / "slurm" / "run_model.sbatch")]
        print(" ".join(cmd))
        if not args.dry_run:
            print(subprocess.check_output(cmd, text=True, cwd=ROOT).strip())
            if not args.after:
                in_use += tp
            if free is not None:
                free -= tp


if __name__ == "__main__":
    main()
