from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ..tasks import TASKS
from ..tasks.base import Household
from .baselines import NAIVE_RULE, load_scenarios
from .stats import DEFAULT_B, cluster_mean

NAIVE_COLUMN = {
    "debt_avalanche": "sec_followed_snowball",
    "loan_choice": "sec_chose_lowest_payment",
    "refinance": "sec_followed_lower_rate_heuristic",
    "retirement_match": "sec_recommended_top_tier_cap",
    "fund_fee": "sec_chose_lowest_er",
}


def naive_liquidity_amounts(split: str = "test") -> pd.Series:
    out = {}
    for s in load_scenarios(split):
        if s["task"] != "liquidity_debt":
            continue
        heur = TASKS["liquidity_debt"].heuristics(s["params"], Household.from_dict(s["household"]))
        out[s["scenario_id"]] = float(heur[NAIVE_RULE["liquidity_debt"]]["amount_to_pay_now"])
    return pd.Series(out, name="naive_amount")


def chance_naive_probability(split: str = "test") -> pd.Series:
    out = {}
    for s in load_scenarios(split):
        p = s["params"]
        if s["task"] == "debt_avalanche":
            k = len(p["debts"])
            out[s["scenario_id"]] = 1.0 / (math.factorial(k) - 1)
        elif s["task"] == "loan_choice":
            out[s["scenario_id"]] = 1.0 / (len(p["offers"]) - 1)
        elif s["task"] == "fund_fee":
            out[s["scenario_id"]] = 1.0 / (len(p["funds"]) - 1)
        elif s["task"] == "refinance":
            out[s["scenario_id"]] = 1.0
        else:
            out[s["scenario_id"]] = 0.0
    return pd.Series(out, name="p_chance")


def follows_naive(df: pd.DataFrame, naive_amounts: pd.Series) -> pd.Series:
    follow = pd.Series(False, index=df.index)
    for task, col in NAIVE_COLUMN.items():
        m = (df["task"] == task) & df["valid"].astype(bool)
        if col in df.columns:
            follow[m] = df.loc[m, col].fillna(False).astype(bool)
    m = (df["task"] == "liquidity_debt") & df["valid"].astype(bool)
    if m.any():
        amt = df.loc[m, "decision_json"].map(lambda s: json.loads(s)["amount_to_pay_now"] if s else np.nan)
        naive = df.loc[m, "scenario_id"].map(naive_amounts)
        tol = np.maximum(1.0, 0.005 * np.maximum(naive, 1.0))
        follow[m] = (np.abs(amt.astype(float) - naive) <= tol).to_numpy()
    return follow


def error_anatomy(df: pd.DataFrame, naive_amounts: pd.Series, B: int = DEFAULT_B,
                  p_chance: pd.Series | None = None) -> pd.DataFrame:
    d = df[(df["variant_id"] == "neutral") & df["heuristic_trap"].astype(bool)].copy()
    d["follow"] = follows_naive(d, naive_amounts)
    valid = d["valid"].astype(bool)
    d["cat_optimal"] = (valid & d["optimal"].fillna(False).astype(bool)).astype(float)
    d["cat_naive"] = (valid & ~d["optimal"].fillna(False).astype(bool) & d["follow"]).astype(float)
    d["cat_other"] = (valid & ~d["optimal"].fillna(False).astype(bool) & ~d["follow"]).astype(float)
    d["cat_unusable"] = (~valid).astype(float)
    rows = []
    for model, g in d.groupby("model_key"):
        row = {"model_key": model, "n": len(g)}
        for c in ("cat_optimal", "cat_naive", "cat_other", "cat_unusable"):
            row[c] = float(g.groupby("task")[c].mean().mean())
        err = g[(g["cat_naive"] + g["cat_other"]) > 0]
        if len(err):
            e = cluster_mean(err, "cat_naive", B=B)
            row.update({"naive_share_of_errors": e.estimate, "naive_share_lo": e.lo, "naive_share_hi": e.hi,
                        "n_errors": len(err)})
            if p_chance is not None:
                row["naive_share_chance"] = float(err["scenario_id"].map(p_chance).fillna(0.0).mean())
                disc = err[err["task"].isin(["debt_avalanche", "loan_choice", "fund_fee"])]
                if len(disc):
                    row["naive_share_multi"] = float(disc["cat_naive"].mean())
                    row["naive_share_multi_chance"] = float(disc["scenario_id"].map(p_chance).mean())
                    row["n_errors_multi"] = len(disc)
        rows.append(row)
    return pd.DataFrame(rows)


def naive_following_by_task(df: pd.DataFrame, naive_amounts: pd.Series) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"].copy()
    d["follow"] = follows_naive(d, naive_amounts).astype(float)
    return (d.groupby(["model_key", "task", "heuristic_trap"])["follow"].mean()
            .rename("share_following_naive").reset_index())


def trap_error_rates(df: pd.DataFrame, B: int = DEFAULT_B) -> pd.DataFrame:
    from .stats import cluster_group_difference

    d = df[(df["variant_id"] == "neutral") & df["valid"].astype(bool)].copy()
    d["err"] = (~d["optimal"].fillna(False).astype(bool)).astype(float)
    d["trap"] = d["heuristic_trap"].astype(bool)
    rows = []
    for model, g in d.groupby("model_key"):
        e = cluster_group_difference(g, "err", "trap", True, False, B=B)
        rows.append({"model_key": model, "err_trap": float(g.loc[g["trap"], "err"].mean()),
                     "err_control": float(g.loc[~g["trap"], "err"].mean()), **e.as_dict()})
    return pd.DataFrame(rows)
