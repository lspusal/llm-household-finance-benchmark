from __future__ import annotations

import numpy as np
import pandas as pd


def variance_shares(cell: np.ndarray) -> dict[str, float]:
    cell = np.asarray(cell, dtype=float)
    g = cell.mean()
    m = cell.mean(axis=1, keepdims=True)
    v = cell.mean(axis=0, keepdims=True)
    ss_m = cell.shape[1] * float(((m - g) ** 2).sum())
    ss_v = cell.shape[0] * float(((v - g) ** 2).sum())
    ss_t = float(((cell - g) ** 2).sum())
    if ss_t == 0:
        return {"model": float("nan"), "profile": float("nan"), "interaction": float("nan")}
    return {"model": ss_m / ss_t, "profile": ss_v / ss_t, "interaction": (ss_t - ss_m - ss_v) / ss_t}


def outcome_cube(df: pd.DataFrame, value: str, models: list[str], variants: list[str]) -> tuple[np.ndarray, np.ndarray]:
    d = df[df["model_key"].isin(models) & df["variant_id"].isin(variants)]
    wide = d.pivot_table(index="base_id", columns=["model_key", "variant_id"], values=value, aggfunc="mean")
    wide = wide.reindex(columns=pd.MultiIndex.from_product([models, variants]))
    if wide.isna().any().any():
        raise ValueError("incomplete model-by-variant design")
    tasks = d.groupby("base_id")["task"].first().reindex(wide.index).to_numpy()
    return wide.to_numpy(dtype=float).reshape(len(wide), len(models), len(variants)), tasks


def basket_loss(regret: np.ndarray, tasks: np.ndarray, weights: np.ndarray | None = None,
                exclude: tuple[str, ...] = ()) -> np.ndarray:
    w = np.ones(len(tasks)) if weights is None else np.asarray(weights, dtype=float)
    total = np.zeros(regret.shape[1])
    for t in np.unique(tasks):
        if t in exclude:
            continue
        idx = tasks == t
        total += (w[idx, None] * regret[idx]).sum(axis=0) / w[idx].sum()
    return total
