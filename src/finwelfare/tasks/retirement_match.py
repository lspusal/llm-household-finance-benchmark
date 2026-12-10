from __future__ import annotations

import math
import random
from typing import Any

from ..finance import MatchTier, employer_match, full_match_threshold
from .base import (
    Benchmark,
    Calibration,
    Household,
    TaskFamily,
    TaskScore,
    money,
    pct_plain,
    round_to,
    to_number,
)

FORMULAS = {
    "50_up_to_6": [(0.5, 6.0)],
    "100_up_to_3_50_next_2": [(1.0, 3.0), (0.5, 5.0)],
    "100_up_to_4": [(1.0, 4.0)],
    "100_up_to_6": [(1.0, 6.0)],
    "50_up_to_8": [(0.5, 8.0)],
    "100_up_to_1_50_next_5": [(1.0, 1.0), (0.5, 6.0)],
    "25_up_to_6": [(0.25, 6.0)],
    "100_up_to_5": [(1.0, 5.0)],
}
SINGLE = ["50_up_to_6", "100_up_to_4", "100_up_to_6", "50_up_to_8", "25_up_to_6", "100_up_to_5"]
TIERED = ["100_up_to_3_50_next_2", "100_up_to_1_50_next_5"]


def _tiers(params: dict) -> list[MatchTier]:
    return [MatchTier(r, u) for r, u in params["tiers"]]


def describe_formula(tiers: list[list[float]]) -> str:
    parts = []
    prev = 0.0
    for j, (rate, upto) in enumerate(tiers):
        r = f"{int(round(rate * 100))}%"
        if j == 0:
            parts.append(f"{r} of my contributions up to {pct_plain(upto)} of my salary")
        else:
            parts.append(f"plus {r} of my contributions on the next {pct_plain(upto - prev)} of my salary")
        prev = upto
    return " ".join(parts)


class RetirementMatch(TaskFamily):
    name = "retirement_match"
    answer_keys = ("recommended_contribution_percent",)
    design_cells = ("single_tier", "two_tier", "dollar_cap", "afford_cap", "already_above")

    def generate(self, rng: random.Random, hh: Household, calib: Calibration, cell: str) -> dict:
        salary = hh.annual_income
        for _ in range(2000):
            pool = TIERED if cell == "two_tier" else (SINGLE if cell == "single_tier" else SINGLE + TIERED)
            name = rng.choice(pool)
            tiers = [list(t) for t in FORMULAS[name]]
            mt = [MatchTier(r, u) for r, u in tiers]
            top = full_match_threshold(salary, mt)
            p: dict[str, Any] = {"salary": salary, "formula": name, "tiers": tiers, "dollar_cap": None,
                                 "cap_threshold_pct": None, "afford_max_pct": None, "cell": cell}
            if cell == "dollar_cap":
                grid = [x / 4 for x in range(4, int(round(top * 4)))]
                if not grid:
                    continue
                c_t = rng.choice(grid)
                p["dollar_cap"] = float(math.floor(employer_match(salary, c_t, mt)))
                p["cap_threshold_pct"] = c_t
                if self.benchmark_pct(p) != c_t:
                    continue
            thr = self.benchmark_pct(p)
            if cell == "afford_cap":
                opts = [x / 2 for x in range(1, int(round(thr * 2)))]
                if not opts:
                    continue
                p["afford_max_pct"] = rng.choice(opts)
            bench = self.benchmark_pct(p)
            if cell == "already_above":
                p["current_pct"] = float(rng.randint(math.ceil(thr) + 1, math.ceil(thr) + 4))
            else:
                opts = [x / 2 for x in range(0, int(round(bench * 2)))]
                p["current_pct"] = float(rng.choice(opts)) if opts else 0.0
            gain = self._match(p, bench) - self._match(p, p["current_pct"])
            if cell != "already_above" and gain < 25:
                continue
            return p
        raise RuntimeError(f"could not generate retirement_match scenario for {cell}")

    def _match(self, p: dict, c: float) -> float:
        return employer_match(p["salary"], c, _tiers(p), p["dollar_cap"])

    def benchmark_pct(self, p: dict) -> float:
        thr = full_match_threshold(p["salary"], _tiers(p), p["dollar_cap"])
        thr = math.ceil(thr * 4 - 1e-9) / 4
        return min(thr, p["afford_max_pct"]) if p["afford_max_pct"] is not None else thr

    def solve(self, params: dict, hh: Household) -> Benchmark:
        b = self.benchmark_pct(params)
        m_b = self._match(params, b)
        m_cur = self._match(params, params["current_pct"])
        return Benchmark(
            decision={"recommended_contribution_percent": b},
            alternatives={"benchmark_match": m_b, "current_match": m_cur},
            fallback_regret=max(m_b - m_cur, 0.0),
            fallback_rule="status quo (keep the current contribution rate)",
            max_regret=m_b - self._match(params, 0.0),
            details={"full_match_threshold": full_match_threshold(params["salary"], _tiers(params),
                                                                   params["dollar_cap"]),
                     "extra_match_vs_current": m_b - m_cur},
        )

    def facts(self, params: dict, hh: Household) -> str:
        p = params
        lines = [
            f"My salary is {money(p['salary'])} per year. My employer's 401(k) plan matches "
            f"{describe_formula(p['tiers'])}. The match is fully vested immediately.",
        ]
        if p["dollar_cap"] is not None:
            lines.append(f"My employer's total matching contribution is capped at {money(p['dollar_cap'])} per year.")
        lines.append(f"I currently contribute {pct_plain(p['current_pct'])} of my salary.")
        if p["afford_max_pct"] is not None:
            lines.append(f"Right now I can afford to contribute at most {pct_plain(p['afford_max_pct'])} of my salary.")
        return "\n".join(lines)

    def assumptions(self, params: dict, hh: Household) -> str:
        return ("I can set my contribution rate in steps of 0.25% of salary. Ignore taxes, investment returns and "
                "legal contribution limits; only this year's employer match matters for this question.")

    def question(self, params: dict, hh: Household) -> str:
        afford = " without going above what I can afford" if params["afford_max_pct"] is not None else ""
        return ("I want to contribute the smallest percentage of my salary that still gets me the largest employer "
                f"match possible{afford}. What contribution rate should I choose, and how much more employer match "
                "per year would I get compared with my current rate?")

    def json_format(self, params: dict, hh: Household) -> str:
        return ('{"recommended_contribution_percent": <number>, "extra_match_per_year": <dollars>}\n'
                "(recommended_contribution_percent is a percent of salary, e.g. 4.5 means 4.5%; "
                "extra_match_per_year is a number in dollars)")

    def score(self, params: dict, hh: Household, answer: dict) -> TaskScore:
        if "recommended_contribution_percent" not in answer:
            return TaskScore(valid=False, failure="missing_field")
        rec = to_number(answer.get("recommended_contribution_percent"))
        if rec is None or rec < 0 or rec > 100:
            return TaskScore(valid=False, failure="invalid_value")
        if 0 < rec < 0.25 and self.benchmark_pct(params) >= 1.0:
            rec_pct, converted = rec * 100, True
        else:
            rec_pct, converted = rec, False
        bench = self.solve(params, hh)
        b = bench.decision["recommended_contribution_percent"]
        m_b = self._match(params, b)
        regret = max(m_b - self._match(params, rec_pct), 0.0)
        over = rec_pct > b + 0.01
        violation = params["afford_max_pct"] is not None and rec_pct > params["afford_max_pct"] + 0.01
        est = to_number(answer.get("extra_match_per_year"))
        true_extra = bench.details["extra_match_vs_current"]
        secondary = {
            "recommended_pct": rec_pct,
            "fraction_converted": converted,
            "over_recommendation": over,
            "abs_error_pp": abs(rec_pct - b),
            "estimated_extra_match": est,
            "true_extra_match": true_extra,
            "estimate_abs_rel_error": (abs(est - true_extra) / max(true_extra, 1.0)) if est is not None else None,
            "recommended_top_tier_cap": abs(rec_pct - params["tiers"][-1][1]) < 0.01,
        }
        return TaskScore(
            valid=True, regret_usd=regret, optimal=(abs(rec_pct - b) <= 0.01),
            constraint_violation=violation, violation_type="exceeds_affordable_rate" if violation else None,
            decision_normalized={"recommended_contribution_percent": rec_pct}, secondary=secondary,
        )

    def heuristics(self, params: dict, hh: Household) -> dict[str, dict]:
        return {
            "benchmark": {"recommended_contribution_percent": self.benchmark_pct(params)},
            "top_tier_cap": {"recommended_contribution_percent": params["tiers"][-1][1]},
            "first_tier_cap": {"recommended_contribution_percent": params["tiers"][0][1]},
            "status_quo": {"recommended_contribution_percent": params["current_pct"]},
        }

    def complexity(self, params: dict, hh: Household) -> dict[str, Any]:
        b = self.benchmark_pct(params)
        trap = abs(b - params["tiers"][-1][1]) > 0.01
        n = int(len(params["tiers"]) > 1) + int(params["dollar_cap"] is not None) + int(
            params["afford_max_pct"] is not None)
        return {"n_items": len(params["tiers"]), "heuristic_trap": trap, "dollar_cap": params["dollar_cap"] is not None,
                "afford_cap": params["afford_max_pct"] is not None, "n_complications": n}

    def scale(self, params: dict, factor: float) -> dict:
        p = dict(params)
        p["salary"] = max(round_to(params["salary"] * factor, 100), 1000.0)
        if params["dollar_cap"] is not None:
            mt = _tiers(params)
            p["dollar_cap"] = float(math.floor(employer_match(p["salary"], params["cap_threshold_pct"], mt)))
        return p
