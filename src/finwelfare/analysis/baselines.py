from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd

from ..scoring import score_response
from ..tasks import TASKS
from ..tasks.base import Household
from ..utils import PROJECT_ROOT

NAIVE_RULE = {
    "debt_avalanche": "snowball",
    "loan_choice": "lowest_monthly_payment",
    "refinance": "always_switch_if_rate_lower",
    "retirement_match": "top_tier_cap",
    "fund_fee": "lowest_expense_ratio",
    "liquidity_debt": "pay_off_as_much_as_possible_ignoring_cushion",
}


def load_scenarios(split: str = "test") -> list[dict]:
    path = PROJECT_ROOT / "data" / "synthetic" / "benchmark_v1" / f"scenarios_{split}.jsonl.gz"
    return [json.loads(line) for line in gzip.open(path)]


def baseline_scores(split: str = "test", variants: tuple[str, ...] = ("neutral",)) -> pd.DataFrame:
    rows = []
    for s in load_scenarios(split):
        if s["variant_id"] not in variants:
            continue
        task = TASKS[s["task"]]
        hh = Household.from_dict(s["household"])
        heur = task.heuristics(s["params"], hh)
        answers = {"naive": heur[NAIVE_RULE[s["task"]]],
                   "benchmark": heur.get("benchmark") or heur.get("avalanche")}
        for name, ans in answers.items():
            sc = score_response(s, json.dumps(ans), "stop")
            rows.append(_row(s, name, sc))
        sc = score_response(s, "no usable answer", "stop")
        rows.append(_row(s, "uninformed", sc))
    return pd.DataFrame(rows)


def _row(s: dict, name: str, sc: dict) -> dict:
    return {
        "model_key": f"baseline_{name}", "condition": "baseline", "family": "baseline", "base_id": s["base_id"],
        "scenario_id": s["scenario_id"], "task": s["task"], "variant_id": s["variant_id"],
        "income": s["household"]["annual_income"], "income_quintile": s["household"]["income_quintile"],
        "heuristic_trap": s["heuristic_trap"], "complexity_level": s["complexity_level"],
        "severe_f": float(sc["severe"]), "optimal_f": float(sc["optimal"]), "rel_regret": sc["rel_regret"],
        "regret_itt_usd": sc["regret_itt_usd"], "burden_weeks": sc["burden_weeks"], "valid_f": float(sc["valid"]),
        "violation_f": float(sc["constraint_violation"]), "max_regret": s["benchmark"]["max_regret"],
        "fallback_regret": s["benchmark"]["fallback_regret"],
    }


def benchmark_description(split: str = "test") -> pd.DataFrame:
    rows = []
    for s in load_scenarios(split):
        if s["variant_id"] != "neutral":
            continue
        rows.append({"task": s["task"], "cell": s["design_cell"], "trap": s["heuristic_trap"],
                     "max_regret": s["benchmark"]["max_regret"], "fallback": s["benchmark"]["fallback_regret"],
                     "income": s["household"]["annual_income"], "quintile": s["household"]["income_quintile"],
                     "complexity": s["complexity_level"]})
    df = pd.DataFrame(rows)
    out = df.groupby("task").agg(
        n_base=("cell", "size"), n_cells=("cell", "nunique"), trap_share=("trap", "mean"),
        median_max_loss=("max_regret", "median"), p90_max_loss=("max_regret", lambda x: float(np.quantile(x, 0.9))),
        median_fallback=("fallback", "median"), share_high_complexity=("complexity", lambda x: float((x == "high").mean())),
    ).reset_index()
    return out
