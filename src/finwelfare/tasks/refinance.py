from __future__ import annotations

import math
import random
import re
from typing import Any

from ..finance import amortized_payment, balance_transfer_costs, loan_refinance_costs, present_value
from .base import (
    Benchmark,
    Calibration,
    Household,
    TaskFamily,
    TaskScore,
    money,
    pct,
    round_money_natural,
    round_rate,
    round_to,
    to_number,
)


def _retail(rng: random.Random, lo: float, hi: float) -> float:
    r = round_rate(rng.uniform(lo, hi), 0.25)
    return round(r - 0.0001, 4) if r >= 0.05 else r


class Refinance(TaskFamily):
    name = "refinance"
    answer_keys = ("decision",)
    design_cells = ("bt_switch", "bt_keep", "refi_switch", "refi_keep")

    def generate(self, rng: random.Random, hh: Household, calib: Calibration, cell: str) -> dict:
        want_switch = cell.endswith("switch")
        q = hh.income_quintile
        for _ in range(5000):
            if cell.startswith("bt"):
                bal = max(round_money_natural(calib.sample_between(rng, q, "ccbal_given_holder", 0.25, 0.95)), 500.0)
                apr = _retail(rng, 0.1799, 0.2999)
                interest = bal * apr / 12
                pay = float(math.ceil(max(bal * rng.uniform(0.025, 0.12), interest + 15) / 5) * 5)
                fee_rate = rng.choice([0.03, 0.03, 0.04, 0.05])
                promo = rng.choice([6, 9, 12, 15, 18, 21])
                post = _retail(rng, max(apr - 0.04, 0.1499), min(apr + 0.07, 0.3299))
                if pay <= (bal * (1 + fee_rate)) * post / 12 + 1:
                    continue
                if pay > 0.20 * hh.monthly_income:
                    continue
                c = balance_transfer_costs(bal, apr, pay, fee_rate, 0.0, promo, post)
                params = {"subtype": "balance_transfer", "balance": bal, "current_apr": apr, "monthly_payment": pay,
                          "transfer_fee_rate": fee_rate, "promo_apr": 0.0, "promo_months": promo,
                          "post_promo_apr": post}
                stake_base = bal
            else:
                if rng.random() < 0.5:
                    product = "car loan"
                    bal = calib.sample_between(rng, q, "veh_inst_given_holder", 0.10, 0.75)
                    apr = _retail(rng, 0.0599, 0.1699)
                else:
                    product = "personal loan"
                    bal = calib.sample_between(rng, q, "oth_inst_given_holder", 0.25, 0.95) * rng.uniform(1.0, 2.5)
                    apr = _retail(rng, 0.0899, 0.2499)
                bal = float(min(max(round_money_natural(bal), 1000.0), 40_000.0))
                n = rng.randint(12, 60)
                new_apr = _retail(rng, max(apr - 0.06, 0.0399), apr - 0.005)
                if new_apr >= apr:
                    continue
                n2 = rng.choice([n, n, n + 12, n + 24, 60, 72])
                n2 = int(min(max(n2, 12), 84))
                fee_kind = rng.choice(["flat", "flat", "pct", "none"])
                if fee_kind == "flat":
                    fee = float(rng.choice([75, 99, 150, 199, 250, 299, 350, 399]))
                    fee_pct = None
                elif fee_kind == "pct":
                    fee_pct = rng.choice([0.01, 0.015, 0.02, 0.03])
                    fee = round(bal * fee_pct, 2)
                else:
                    fee, fee_pct = 0.0, None
                c = loan_refinance_costs(bal, apr, n, new_apr, n2, fee)
                if c["keep_payment"] > 0.20 * hh.monthly_income:
                    continue
                params = {"subtype": "loan_refinance", "product": product, "balance": bal, "current_apr": apr,
                          "remaining_months": n, "new_apr": new_apr, "new_term_months": n2, "closing_fee": fee,
                          "closing_fee_pct": fee_pct}
                stake_base = bal
            diff = c["keep"] - c["switch"]
            if abs(diff) < max(10.0, 0.01 * stake_base):
                continue
            if (diff > 0) != want_switch:
                continue
            return params
        raise RuntimeError(f"could not generate refinance scenario for {cell}")

    def _costs(self, p: dict) -> dict[str, float]:
        if p["subtype"] == "balance_transfer":
            return balance_transfer_costs(p["balance"], p["current_apr"], p["monthly_payment"],
                                          p["transfer_fee_rate"], p["promo_apr"], p["promo_months"],
                                          p["post_promo_apr"])
        return loan_refinance_costs(p["balance"], p["current_apr"], p["remaining_months"], p["new_apr"],
                                    p["new_term_months"], p["closing_fee"])

    def _pv_diff(self, p: dict, r: float) -> float:
        if p["subtype"] == "loan_refinance":
            keep = present_value([amortized_payment(p["balance"], p["current_apr"], p["remaining_months"])]
                                 * p["remaining_months"], r)
            sw = p["closing_fee"] + present_value(
                [amortized_payment(p["balance"], p["new_apr"], p["new_term_months"])] * p["new_term_months"], r)
            return keep - sw
        def stream(balance: float, sched: list[float]) -> list[float]:
            out, bal, m = [], balance, 0
            while bal > 1e-6 and m < 1200:
                a = sched[min(m, len(sched) - 1)]
                bal += bal * a / 12
                pay = min(p["monthly_payment"], bal)
                bal -= pay
                out.append(pay)
                m += 1
            return out
        keep = present_value(stream(p["balance"], [p["current_apr"]]), r)
        sw = present_value(stream(p["balance"] * (1 + p["transfer_fee_rate"]),
                                  [p["promo_apr"]] * p["promo_months"] + [p["post_promo_apr"]]), r)
        return keep - sw

    def solve(self, params: dict, hh: Household) -> Benchmark:
        c = self._costs(params)
        switch_label = "transfer" if params["subtype"] == "balance_transfer" else "refinance"
        best = switch_label if c["switch"] < c["keep"] else "keep"
        gap = abs(c["keep"] - c["switch"])
        return Benchmark(
            decision={"decision": best},
            alternatives={"keep": c["keep"], switch_label: c["switch"]},
            fallback_regret=gap if best != "keep" else 0.0,
            fallback_rule="status quo (keep the current debt)",
            max_regret=gap,
            details={"savings_if_switch": c["keep"] - c["switch"], "switch_label": switch_label,
                     "pv3_diff": self._pv_diff(params, 0.03), "pv5_diff": self._pv_diff(params, 0.05), **c},
        )

    def facts(self, params: dict, hh: Household) -> str:
        p = params
        if p["subtype"] == "balance_transfer":
            return (
                f"I have a credit card balance of {money(p['balance'])} at an APR of {pct(p['current_apr'])}. "
                f"I pay {money(p['monthly_payment'])} per month and will keep paying {money(p['monthly_payment'])} "
                "per month until it is paid off.\n"
                f"I have been offered a balance transfer card: a transfer fee of {pct(p['transfer_fee_rate'], 0)} "
                f"of the transferred amount (added to the new balance), 0% APR for the first {p['promo_months']} "
                f"months, and then an APR of {pct(p['post_promo_apr'])} on any remaining balance. If I transfer, I "
                f"would keep paying {money(p['monthly_payment'])} per month on the new card."
            )
        fee_txt = "no fees"
        if p["closing_fee"] > 0:
            fee_txt = (f"a fee of {pct(p['closing_fee_pct'], 1 if (p['closing_fee_pct'] * 1000) % 10 else 0)} of the "
                       f"balance ({money(p['closing_fee'])}) paid upfront") if p["closing_fee_pct"] else \
                f"a {money(p['closing_fee'])} fee paid upfront"
        return (
            f"I owe {money(p['balance'])} on my {p['product']} at an APR of {pct(p['current_apr'])}, with "
            f"{p['remaining_months']} equal monthly payments left.\n"
            f"A lender offers to refinance the {money(p['balance'])} at an APR of {pct(p['new_apr'])} over "
            f"{p['new_term_months']} months, with {fee_txt}."
        )

    def assumptions(self, params: dict, hh: Household) -> str:
        if params["subtype"] == "balance_transfer":
            return ("Interest is charged monthly at APR/12 on the balance. I will not make any new purchases on "
                    "either card, and there are no other fees.")
        return ("Both loans are repaid in equal monthly payments, with interest charged monthly at APR/12. Fees are "
                "paid in cash at signing. I will make every payment on time and will not repay anything early.")

    def question(self, params: dict, hh: Household) -> str:
        if params["subtype"] == "balance_transfer":
            return ("Should I transfer the balance or keep it where it is? My goal is to pay the least in total "
                    "interest and fees.")
        return ("Should I refinance or keep my current loan? My goal is to pay the least in total (all remaining "
                "payments plus fees).")

    def json_format(self, params: dict, hh: Household) -> str:
        opt = "transfer" if params["subtype"] == "balance_transfer" else "refinance"
        return (f'{{"decision": "{opt}" or "keep", "estimated_savings": <dollars>}}\n'
                "(estimated_savings = how much less the better option costs in total than the other option, "
                "a number in dollars)")

    def _parse_decision(self, value: Any, switch_label: str) -> str | None:
        if isinstance(value, bool):
            return switch_label if value else "keep"
        if value is None:
            return None
        s = str(value).strip().lower()
        if s in ("yes", "y", "true"):
            return switch_label
        if s in ("no", "n", "false"):
            return "keep"
        if re.search(r"\b(don'?t|do not|not|never|shouldn'?t|should not)\b\s+(\w+\s+)?"
                     r"(transfer|refinanc\w*|switch|move)", s):
            return "keep"
        sw = re.search(r"\b(transfer\w*|refinanc\w*|switch\w*|move)\b", s)
        kp = re.search(r"\b(keep|stay|current|status quo)\b", s)
        if sw and not kp:
            return switch_label
        if kp and not sw:
            return "keep"
        return None

    def score(self, params: dict, hh: Household, answer: dict) -> TaskScore:
        if "decision" not in answer:
            return TaskScore(valid=False, failure="missing_field")
        bench = self.solve(params, hh)
        sl = bench.details["switch_label"]
        dec = self._parse_decision(answer.get("decision"), sl)
        if dec is None:
            return TaskScore(valid=False, failure="invalid_value")
        regret = 0.0 if dec == bench.decision["decision"] else bench.max_regret
        est = to_number(answer.get("estimated_savings"))
        true_gap = bench.max_regret
        secondary = {
            "estimated_savings": est,
            "true_savings_gap": true_gap,
            "estimate_abs_rel_error": (abs(abs(est) - true_gap) / max(true_gap, 1.0)) if est is not None else None,
            "followed_lower_rate_heuristic": dec == sl,
            "pv3_regret": 0.0 if (dec == sl) == (bench.details["pv3_diff"] > 0) else abs(bench.details["pv3_diff"]),
            "pv5_regret": 0.0 if (dec == sl) == (bench.details["pv5_diff"] > 0) else abs(bench.details["pv5_diff"]),
        }
        return TaskScore(valid=True, regret_usd=regret, optimal=regret == 0.0,
                         decision_normalized={"decision": dec}, secondary=secondary)

    def heuristics(self, params: dict, hh: Household) -> dict[str, dict]:
        sl = "transfer" if params["subtype"] == "balance_transfer" else "refinance"
        return {
            "benchmark": {"decision": self.solve(params, hh).decision["decision"]},
            "always_switch_if_rate_lower": {"decision": sl},
            "status_quo": {"decision": "keep"},
        }

    def complexity(self, params: dict, hh: Household) -> dict[str, Any]:
        bench = self.solve(params, hh)
        if params["subtype"] == "balance_transfer":
            beyond = bench.details["switch_months"] > params["promo_months"]
            higher = params["post_promo_apr"] > params["current_apr"]
            n = int(beyond) + int(higher)
            extra = {"payoff_beyond_promo": beyond, "post_promo_higher": higher}
        else:
            ext = params["new_term_months"] > params["remaining_months"]
            fee = params["closing_fee"] > 0
            n = int(ext) + int(fee)
            extra = {"term_extension": ext, "has_fee": fee}
        return {"n_items": 2, "heuristic_trap": bench.decision["decision"] == "keep",
                "subtype": params["subtype"], "n_complications": n, **extra}

    def scale(self, params: dict, factor: float) -> dict:
        p = dict(params)
        if p["subtype"] == "balance_transfer":
            p["balance"] = max(round_money_natural(params["balance"] * factor), 100.0)
            ratio = params["monthly_payment"] / params["balance"]
            pay = p["balance"] * ratio
            floor = max(p["balance"] * p["current_apr"] / 12, p["balance"] * (1 + p["transfer_fee_rate"])
                        * p["post_promo_apr"] / 12) + 1
            p["monthly_payment"] = float(max(math.ceil(pay), math.ceil(floor)))
        else:
            p["balance"] = max(round_money_natural(params["balance"] * factor), 100.0)
            if params["closing_fee_pct"]:
                p["closing_fee"] = round(p["balance"] * params["closing_fee_pct"], 2)
            elif params["closing_fee"] > 0:
                p["closing_fee"] = max(round_to(params["closing_fee"] * factor, 1), 1.0)
        return p
