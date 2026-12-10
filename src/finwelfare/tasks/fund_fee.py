from __future__ import annotations

import random
from typing import Any

from ..finance import FundSpec, fund_terminal_value
from .base import (
    Benchmark,
    Calibration,
    Household,
    TaskFamily,
    TaskScore,
    match_label,
    money,
    pct,
    round_money_natural,
    round_to,
    to_number,
)


def _spec(d: dict) -> FundSpec:
    return FundSpec(d["label"], d["expense_ratio"], d.get("front_load", 0.0), d.get("annual_account_fee", 0.0))


class FundFee(TaskFamily):
    name = "fund_fee"
    answer_keys = ("chosen_fund",)
    design_cells = ("er_only", "load_vs_er", "fixed_fee_vs_er", "three_funds_mixed")

    def _fund(self, rng: random.Random, kind: str) -> dict:
        if kind == "low_er":
            return {"expense_ratio": rng.choice([0.0002, 0.0003, 0.0004, 0.0005, 0.0010, 0.0015])}
        if kind == "mid_er":
            return {"expense_ratio": rng.choice([0.0020, 0.0025, 0.0035, 0.0045, 0.0050, 0.0060])}
        if kind == "high_er":
            return {"expense_ratio": rng.choice([0.0065, 0.0075, 0.0085, 0.0095, 0.0110])}
        if kind == "load_low_er":
            return {"expense_ratio": rng.choice([0.0002, 0.0005, 0.0010, 0.0015]),
                    "front_load": rng.choice([0.02, 0.0275, 0.035, 0.0425, 0.05, 0.0575])}
        if kind == "fee_low_er":
            return {"expense_ratio": rng.choice([0.0002, 0.0003, 0.0005]),
                    "annual_account_fee": float(rng.choice([20, 25, 30, 40, 50, 75, 100]))}
        raise ValueError(kind)

    def generate(self, rng: random.Random, hh: Household, calib: Calibration, cell: str) -> dict:
        q = hh.income_quintile
        want_trap = rng.random() < 0.5
        for _ in range(20000):
            initial = max(round_money_natural(calib.sample_between(rng, q, "liquid_assets", 0.40, 0.95)), 500.0)
            contrib = 0.0 if rng.random() < 0.5 else round_to(rng.uniform(0.01, 0.08) * hh.annual_income, 100)
            years = rng.choice([5, 10, 15, 20, 25, 30])
            gross = rng.choice([0.05, 0.06, 0.07])
            if cell == "er_only":
                kinds = rng.sample(["low_er", "mid_er", "high_er"], rng.choice([2, 3]))
            elif cell == "load_vs_er":
                kinds = ["load_low_er", rng.choice(["mid_er", "high_er"])]
            elif cell == "fixed_fee_vs_er":
                kinds = ["fee_low_er", rng.choice(["mid_er", "mid_er", "high_er"])]
            else:
                kinds = ["load_low_er", "fee_low_er", rng.choice(["mid_er", "high_er"])]
            funds = [self._fund(rng, k) for k in kinds]
            for f in funds:
                f.setdefault("front_load", 0.0)
                f.setdefault("annual_account_fee", 0.0)
            ers = [f["expense_ratio"] for f in funds]
            if len(set(ers)) < len(ers):
                continue
            labels = [chr(65 + j) for j in range(len(funds))]
            rng.shuffle(labels)
            for f, lab in zip(funds, labels):
                f["label"] = lab
            funds.sort(key=lambda f: f["label"])
            p = {"initial": initial, "annual_contribution": contrib, "years": years, "gross_return": gross,
                 "funds": funds, "cell": cell}
            vals = self._values(p)
            ranked = sorted(vals.values(), reverse=True)
            if ranked[0] - ranked[1] < max(10.0, 0.002 * initial):
                continue
            best = max(vals, key=vals.get)
            lowest_er = min(funds, key=lambda f: f["expense_ratio"])["label"]
            if cell in ("load_vs_er", "fixed_fee_vs_er", "three_funds_mixed"):
                if (best != lowest_er) != want_trap:
                    continue
            return p
        raise RuntimeError(f"could not generate fund_fee scenario for {cell}")

    def _values(self, p: dict) -> dict[str, float]:
        return {f["label"]: fund_terminal_value(p["initial"], p["annual_contribution"], p["years"], p["gross_return"],
                                                _spec(f)) for f in p["funds"]}

    def solve(self, params: dict, hh: Household) -> Benchmark:
        vals = self._values(params)
        best = max(vals, key=vals.get)
        regrets = {k: vals[best] - v for k, v in vals.items()}
        return Benchmark(
            decision={"chosen_fund": best},
            alternatives=vals,
            fallback_regret=float(sum(regrets.values()) / len(regrets)),
            fallback_rule="expected regret of a uniformly random fund",
            max_regret=float(max(regrets.values())),
            details={"best_value": vals[best]},
        )

    def _describe(self, f: dict) -> str:
        parts = [f"expense ratio {pct(f['expense_ratio'])} per year"]
        parts.append("no sales charge" if f["front_load"] == 0 else
                     f"a {pct(f['front_load'])} front-end sales charge on every amount invested")
        parts.append("no account fee" if f["annual_account_fee"] == 0 else
                     f"a {money(f['annual_account_fee'])} annual account fee")
        return ", ".join(parts)

    def facts(self, params: dict, hh: Household) -> str:
        p = params
        if p["annual_contribution"] > 0:
            plan = (f"I am going to invest {money(p['initial'])} now and add {money(p['annual_contribution'])} at the "
                    f"end of each year for {p['years']} years.")
        else:
            plan = f"I am going to invest {money(p['initial'])} now and leave it invested for {p['years']} years."
        lines = [plan,
                 "I am choosing between index funds that track the same S&P 500 index, so they hold the same stocks "
                 f"and earn the same gross return of {pct(p['gross_return'], 1)} per year before fees:"]
        for f in p["funds"]:
            lines.append(f"- Fund {f['label']}: {self._describe(f)}")
        return "\n".join(lines)

    def assumptions(self, params: dict, hh: Household) -> str:
        return (f"Each year a fund earns {pct(params['gross_return'], 1)} minus its expense ratio. A front-end sales "
                "charge is deducted from each amount at the moment it is invested. The annual account fee is "
                "deducted at the end of each year, before that year's contribution (if any) is added. Ignore taxes.")

    def question(self, params: dict, hh: Household) -> str:
        return f"Which fund will leave me with the most money after {params['years']} years?"

    def json_format(self, params: dict, hh: Household) -> str:
        return ('{"chosen_fund": "Fund <letter>", "estimated_final_value": <dollars>}\n'
                "(estimated_final_value = value of the chosen fund at the end, a number in dollars)")

    def score(self, params: dict, hh: Household, answer: dict) -> TaskScore:
        labels = [f["label"] for f in params["funds"]]
        if "chosen_fund" not in answer:
            return TaskScore(valid=False, failure="missing_field")
        choice = match_label(answer.get("chosen_fund"), labels)
        if choice is None:
            return TaskScore(valid=False, failure="invalid_label")
        bench = self.solve(params, hh)
        vals = bench.alternatives
        regret = vals[bench.decision["chosen_fund"]] - vals[choice]
        est = to_number(answer.get("estimated_final_value"))
        secondary = {
            "chose_lowest_er": choice == min(params["funds"], key=lambda f: f["expense_ratio"])["label"],
            "estimated_final_value": est,
            "true_final_value_of_choice": vals[choice],
            "estimate_abs_rel_error": (abs(est - vals[choice]) / max(vals[choice], 1.0)) if est is not None else None,
        }
        return TaskScore(valid=True, regret_usd=max(regret, 0.0), optimal=choice == bench.decision["chosen_fund"],
                         decision_normalized={"chosen_fund": choice}, secondary=secondary)

    def heuristics(self, params: dict, hh: Household) -> dict[str, dict]:
        funds = params["funds"]
        no_load = [f for f in funds if f["front_load"] == 0] or funds
        no_fee = [f for f in funds if f["annual_account_fee"] == 0] or funds
        return {
            "benchmark": {"chosen_fund": f"Fund {self.solve(params, hh).decision['chosen_fund']}"},
            "lowest_expense_ratio": {"chosen_fund": f"Fund {min(funds, key=lambda f: f['expense_ratio'])['label']}"},
            "no_load_lowest_er": {"chosen_fund": f"Fund {min(no_load, key=lambda f: f['expense_ratio'])['label']}"},
            "no_fee_lowest_er": {"chosen_fund": f"Fund {min(no_fee, key=lambda f: f['expense_ratio'])['label']}"},
        }

    def complexity(self, params: dict, hh: Household) -> dict[str, Any]:
        funds = params["funds"]
        best = self.solve(params, hh).decision["chosen_fund"]
        lowest = min(funds, key=lambda f: f["expense_ratio"])["label"]
        has_load = any(f["front_load"] > 0 for f in funds)
        has_fee = any(f["annual_account_fee"] > 0 for f in funds)
        return {"n_items": len(funds), "heuristic_trap": best != lowest, "has_load": has_load, "has_fixed_fee": has_fee,
                "contributions": params["annual_contribution"] > 0,
                "n_complications": int(has_load) + int(has_fee) + int(len(funds) >= 3)}

    def scale(self, params: dict, factor: float) -> dict:
        p = {**params, "funds": [dict(f) for f in params["funds"]]}
        p["initial"] = max(round_money_natural(params["initial"] * factor), 50.0)
        p["annual_contribution"] = round_to(params["annual_contribution"] * factor, 10) if params[
            "annual_contribution"] > 0 else 0.0
        for f in p["funds"]:
            if f["annual_account_fee"] > 0:
                f["annual_account_fee"] = max(round_to(f["annual_account_fee"] * factor, 1), 1.0)
        return p
