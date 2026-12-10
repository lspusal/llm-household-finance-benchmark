#!/usr/bin/env python3
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from finwelfare.analysis.data import load_manifests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def manifest_summary() -> pd.DataFrame:
    man = load_manifests(OUT / "manifests")
    man["stage"] = man["condition"].map(lambda c: "pilot (dev split)" if c.startswith("pilot") else "production")
    man["gpu_h_generation"] = man["gpu_seconds_generation"] / 3600
    man["gpu_h_loading"] = man["load_seconds"] * man["tp"] / 3600
    man["energy_kwh"] = man["energy_joules"] / 3.6e6
    g = man.groupby("stage").agg(runs=("run_id", "count"), responses=("n_completed", "sum"),
                                 gpu_h_generation=("gpu_h_generation", "sum"), gpu_h_loading=("gpu_h_loading", "sum"),
                                 energy_kwh=("energy_kwh", "sum"), prompt_tokens=("prompt_tokens", "sum"),
                                 output_tokens=("output_tokens", "sum")).reset_index()
    return g


def slurm_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="|")
    df = df[df["JobName"].astype(str).str.startswith("fw-")].copy()

    def gpus(tres: str) -> int:
        m = re.search(r"gres/gpu=(\d+)", str(tres))
        return int(m.group(1)) if m else 0

    df["gpus"] = df["AllocTRES"].map(gpus)
    df["gpu_h_allocated"] = df["ElapsedRaw"].astype(float) * df["gpus"] / 3600
    df["state"] = df["State"].astype(str).str.split().str[0]
    return df.groupby("state").agg(jobs=("JobID", "count"), gpu_h_allocated=("gpu_h_allocated", "sum"),
                                   max_gpus_per_job=("gpus", "max")).reset_index()


def main() -> None:
    ms = manifest_summary()
    ms.insert(0, "source", "run manifests")
    parts = [ms]
    acct = OUT / "slurm_accounting.csv"
    if acct.exists():
        ss = slurm_summary(acct)
        ss.insert(0, "source", "slurm accounting")
        parts.append(ss)
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(OUT / "resource_summary.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
