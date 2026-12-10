from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TASK_ORDER
from .stats import DEFAULT_B, cluster_mean


def model_summary(df: pd.DataFrame, by: list[str] | None = None, B: int = DEFAULT_B) -> pd.DataFrame:
    by = by or ["model_key", "condition"]
    rows = []
    for keys, g in df.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(by, keys))
        row["n"] = len(g)
        row["n_clusters"] = g["base_id"].nunique()
        for status in ("no_json", "invalid_json", "truncated", "refusal", "empty"):
            row[f"rate_{status}"] = float((g["parse_status"] == status).mean())
        row["rate_invalid_value"] = float((g["parse_status"].isin(["ok", "repaired"]) & ~g["valid"]).mean())
        for name, col in [("valid", "valid_f"), ("optimal", "optimal_f"), ("severe", "severe_f"),
                          ("rel_regret", "rel_regret"), ("burden_weeks", "burden_weeks"),
                          ("violation", "violation_f")]:
            e = cluster_mean(g, col, B=B)
            row.update(e.as_dict(prefix=f"{name}_"))
        row["mean_output_tokens"] = float(g["n_output_tokens"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def task_summary(df: pd.DataFrame, by: list[str] | None = None, B: int = DEFAULT_B) -> pd.DataFrame:
    by = by or ["model_key", "condition"]
    rows = []
    for keys, g in df.groupby(by + ["task"]):
        row = dict(zip(by + ["task"], keys))
        row["n"] = len(g)
        for name, col in [("regret_itt", "regret_itt_usd"), ("regret_cc", "regret_usd"), ("severe", "severe_f"),
                          ("optimal", "optimal_f"), ("valid", "valid_f"), ("burden_weeks", "burden_weeks")]:
            e = cluster_mean(g, col, strata=None, B=B)
            row.update(e.as_dict(prefix=f"{name}_"))
        row["median_regret_itt"] = float(g["regret_itt_usd"].median())
        row["p90_regret_itt"] = float(g["regret_itt_usd"].quantile(0.9))
        row["p99_regret_itt"] = float(g["regret_itt_usd"].quantile(0.99))
        row["fallback_regret_mean"] = float(g["fallback_regret"].mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    out["task"] = pd.Categorical(out["task"], TASK_ORDER, ordered=True)
    return out.sort_values(by + ["task"]).reset_index(drop=True)


def baseline_summary(scen: pd.DataFrame) -> pd.DataFrame:
    return scen.groupby("task")[[c for c in scen.columns if c.startswith("h_")]].mean()


def welfare_weighted(df: pd.DataFrame, eps: float, y_ref: float) -> float:
    w = (y_ref / df["income"].to_numpy()) ** eps
    return float(np.mean(w * df["regret_itt_usd"].to_numpy()))
