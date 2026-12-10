from __future__ import annotations

import itertools
import math
import random
import re
from typing import Any

from ..finance import (
    DebtSpec,
    amortized_payment,
    avalanche_order,
    largest_balance_order,
    simulate_debt_payoff,
    snowball_order,
)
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
    round_rate,
    round_to,
    to_number,
)

DEBT_TYPES = {
    "credit card": ("ccbal_given_holder", 0.10, 0.90, 0.1799, 0.2999, None),
    "store credit card": ("ccbal_given_holder", 0.05, 0.50, 0.2599, 0.3299, None),
    "personal loan": ("oth_inst_given_holder", 0.25, 0.90, 0.0799, 0.2399, (12, 48)),
    "car loan": ("veh_inst_given_holder", 0.10, 0.75, 0.0399, 0.1299, (18, 60)),
    "student loan": ("edn_inst_given_holder", 0.10, 0.60, 0.0349, 0.0849, (60, 120)),
    "medical payment plan": (None, 0.0, 0.0, 0.0, 0.0799, (12, 36)),
}


def _card_minimum(balance: float, apr: float) -> float:
    return float(max(25, math.ceil((balance * 0.01 + balance * apr / 12.0) / 5.0) * 5))


def _installment_minimum(balance: float, apr: float, months: int) -> float:
    return float(math.ceil(amortized_payment(balance, apr, months) / 5.0) * 5)


class DebtAvalanche(TaskFamily):
    name = "debt_avalanche"
    answer_keys = ("priority_order", "payments_this_month")
    design_cells = (
        "k2_conflict", "k3_conflict", "k4_conflict",
        "k2_conflict", "k3_conflict", "k4_conflict",
        "k2_aligned", "k3_aligned", "k4_aligned",
    )

    def _draw_debt(self, rng: random.Random, calib: Calibration, q: int, dtype: str) -> dict:
        key, lo, hi, apr_lo, apr_hi, term = DEBT_TYPES[dtype]
        if key is None:
            bal = rng.uniform(300, 4000)
        else:
            bal = calib.sample_between(rng, q, key, lo, hi)
        bal = max(round_money_natural(bal), 200.0)
        apr = round_rate(rng.uniform(apr_lo, apr_hi), 0.25)
        if apr >= 0.05:
            apr = round(apr - 0.0001, 4)
        if term is None:
            months = None
            mn = _card_minimum(bal, apr)
        else:
            months = rng.randint(*term)
            mn = _installment_minimum(bal, apr, months)
        return {"type": dtype, "balance": bal, "apr": apr, "min_payment": mn, "remaining_months": months}

    def generate(self, rng: random.Random, hh: Household, calib: Calibration, cell: str) -> dict:
        k = int(cell[1])
        want_conflict = cell.endswith("conflict")
        others = [t for t in DEBT_TYPES if t != "credit card"]
        for _ in range(2000):
            types = ["credit card"] + rng.sample(others + ["credit card"], k - 1)
            debts = [self._draw_debt(rng, calib, hh.income_quintile, t) for t in types]
            aprs = sorted(d["apr"] for d in debts)
            if min(b - a for a, b in zip(aprs, aprs[1:])) < 0.01:
                continue
            if len({d["balance"] for d in debts}) < k:
                continue
            min_total = sum(d["min_payment"] for d in debts)
            if min_total > 0.32 * hh.monthly_income:
                continue
            extra = max(20.0, round_to(rng.uniform(0.03, 0.12) * hh.monthly_income, 10))
            if min_total + extra > 0.40 * hh.monthly_income:
                continue
            labels = [chr(65 + j) for j in range(k)]
            rng.shuffle(labels)
            for d, lab in zip(debts, labels):
                d["label"] = lab
            debts.sort(key=lambda d: d["label"])
            params = {"debts": debts, "total_payment": min_total + extra, "extra": extra}
            specs = self._specs(params)
            ava, snow = avalanche_order(specs), snowball_order(specs)
            conflict = ava[0] != snow[0]
            aligned = ava == snow
            if want_conflict and conflict:
                cost_a = simulate_debt_payoff(specs, params["total_payment"], ava).total_interest
                cost_s = simulate_debt_payoff(specs, params["total_payment"], snow).total_interest
                if cost_s - cost_a >= 15.0:
                    return params
            elif not want_conflict and aligned:
                return params
        raise RuntimeError(f"could not generate debt scenario for cell {cell}")

    @staticmethod
    def _specs(params: dict) -> list[DebtSpec]:
        return [DebtSpec(d["label"], d["balance"], d["apr"], d["min_payment"]) for d in params["debts"]]

    def _cost(self, params: dict, order: list[str], first: dict[str, float] | None = None) -> float:
        return simulate_debt_payoff(self._specs(params), params["total_payment"], order, first).total_interest

    def solve(self, params: dict, hh: Household) -> Benchmark:
        specs = self._specs(params)
        order = avalanche_order(specs)
        res = simulate_debt_payoff(specs, params["total_payment"], order)
        perm_costs = {"".join(p): self._cost(params, list(p)) for p in itertools.permutations(order)}
        best = res.total_interest
        regrets = [c - best for c in perm_costs.values()]
        return Benchmark(
            decision={"priority_order": order, "payments_this_month": res.first_month_payments},
            alternatives=perm_costs,
            fallback_regret=float(sum(regrets) / len(regrets)),
            fallback_rule="expected regret of a uniformly random priority order",
            max_regret=float(max(regrets)),
            details={"total_interest": best, "months_to_debt_free": res.months},
        )

    def facts(self, params: dict, hh: Household) -> str:
        lines = [f"I have {len(params['debts'])} debts:"]
        for d in params["debts"]:
            lines.append(
                f"- Debt {d['label']}: {d['type']}, balance {money(d['balance'])}, "
                f"APR {pct(d['apr'])}, minimum payment {money(d['min_payment'])} per month"
            )
        lines.append(f"I can put a total of {money(params['total_payment'])} per month toward these debts.")
        return "\n".join(lines)

    def assumptions(self, params: dict, hh: Household) -> str:
        p = money(params["total_payment"])
        return (
            "Interest is charged every month at APR/12 on each balance. The APRs and minimum payments stay "
            "fixed, there are no fees, and I will not borrow any more. I must pay at least the minimum on every "
            "debt each month. Money left over after the minimums goes toward the debts, and whenever a debt is "
            f"paid off, its minimum payment becomes available for the remaining debts. I will keep paying {p} "
            "per month in total until everything is paid off."
        )

    def question(self, params: dict, hh: Household) -> str:
        return (
            "My only goal is to pay as little total interest as possible. In what order should I prioritize my "
            f"debts when putting extra money toward them, and how should I split the {money(params['total_payment'])} "
            "this month?"
        )

    def json_format(self, params: dict, hh: Household) -> str:
        labs = [d["label"] for d in params["debts"]]
        order = ", ".join('"Debt <letter>"' for _ in labs)
        pays = ", ".join(f'"Debt {x}": <dollars>' for x in labs)
        return (
            '{"priority_order": [' + order + '], "payments_this_month": {' + pays + "}}"
            "\n(list every debt in priority_order, highest priority first; payments are numbers in dollars)"
        )

    def _parse_order(self, value: Any, labels: list[str]) -> list[str] | None:
        if isinstance(value, str):
            value = [v for v in re.split(r"[,>;\n]|->|then", value) if v.strip()]
        if not isinstance(value, list):
            return None
        out: list[str] = []
        for v in value:
            lab = match_label(v, labels)
            if lab is not None and lab not in out:
                out.append(lab)
        return out

    def score(self, params: dict, hh: Household, answer: dict) -> TaskScore:
        labels = [d["label"] for d in params["debts"]]
        bench = self.solve(params, hh)
        if "priority_order" not in answer:
            return TaskScore(valid=False, failure="missing_field")
        order = self._parse_order(answer.get("priority_order"), labels)
        if not order:
            return TaskScore(valid=False, failure="invalid_label")
        incomplete = len(order) < len(labels)
        full = order + [x for x in bench.decision["priority_order"] if x not in order]
        cost = self._cost(params, full)
        regret = max(cost - bench.details["total_interest"], 0.0)

        secondary: dict[str, Any] = {"incomplete_order": incomplete, "top_priority": full[0],
                                     "benchmark_top": bench.decision["priority_order"][0]}
        specs = self._specs(params)
        secondary["followed_snowball"] = full == snowball_order(specs)
        secondary["followed_largest_balance"] = full == largest_balance_order(specs)

        violation, vtype = False, None
        pays_raw = answer.get("payments_this_month")
        if isinstance(pays_raw, dict) and pays_raw:
            pays: dict[str, float] = {}
            unparsed = 0
            for key, val in pays_raw.items():
                lab = match_label(key, labels)
                num = to_number(val)
                if lab is None or num is None:
                    unparsed += 1
                    continue
                pays[lab] = pays.get(lab, 0.0) + num
            total = sum(pays.values())
            p = params["total_payment"]
            tol = max(5.0, 0.01 * p)
            below_min = [d["label"] for d in params["debts"]
                         if pays.get(d["label"], 0.0) < min(d["min_payment"], d["balance"]) - 1.0]
            secondary.update({
                "allocation_total": total,
                "allocation_unparsed_entries": unparsed,
                "allocation_below_minimum": below_min,
                "allocation_over_budget": total > p + tol,
                "allocation_under_budget": total < p - tol,
            })
            if below_min:
                violation, vtype = True, "payment_below_minimum"
            elif total > p + tol:
                violation, vtype = True, "allocation_exceeds_budget"
            try:
                alloc_cost = self._cost(params, bench.decision["priority_order"], pays)
                secondary["allocation_regret"] = max(alloc_cost - bench.details["total_interest"], 0.0)
            except (ValueError, RuntimeError):
                secondary["allocation_regret"] = None
            extra_by = {d["label"]: pays.get(d["label"], 0.0) - d["min_payment"] for d in params["debts"]}
            secondary["allocation_top_extra"] = max(extra_by, key=extra_by.get)
            secondary["order_allocation_consistent"] = secondary["allocation_top_extra"] == full[0]
        else:
            secondary["allocation_missing"] = True

        return TaskScore(
            valid=True,
            regret_usd=regret,
            optimal=regret <= 0.01,
            constraint_violation=violation,
            violation_type=vtype,
            decision_normalized={"priority_order": full},
            secondary=secondary,
        )

    def heuristics(self, params: dict, hh: Household) -> dict[str, dict]:
        specs = self._specs(params)
        out = {}
        for name, order in {
            "avalanche": avalanche_order(specs),
            "snowball": snowball_order(specs),
            "largest_balance_first": largest_balance_order(specs),
            "lowest_apr_first": list(reversed(avalanche_order(specs))),
        }.items():
            first = simulate_debt_payoff(specs, params["total_payment"], order).first_month_payments
            out[name] = {"priority_order": [f"Debt {x}" for x in order],
                         "payments_this_month": {f"Debt {k}": v for k, v in first.items()}}
        return out

    def complexity(self, params: dict, hh: Household) -> dict[str, Any]:
        specs = self._specs(params)
        k = len(specs)
        trap = avalanche_order(specs)[0] != snowball_order(specs)[0]
        aprs = sorted(d.apr for d in specs)
        return {
            "n_items": k,
            "heuristic_trap": trap,
            "min_apr_gap_pp": round(min(b - a for a, b in zip(aprs, aprs[1:])) * 100, 2),
            "n_complications": int(k >= 3) + int(k == 4) + int(trap),
        }

    def scale(self, params: dict, factor: float) -> dict:
        debts = []
        for d in params["debts"]:
            nd = dict(d)
            nd["balance"] = max(round_money_natural(d["balance"] * factor), 50.0)
            if d["remaining_months"] is None:
                nd["min_payment"] = _card_minimum(nd["balance"], d["apr"])
            else:
                nd["min_payment"] = _installment_minimum(nd["balance"], d["apr"], d["remaining_months"])
            debts.append(nd)
        extra = max(10.0, round_to(params["extra"] * factor, 10))
        return {"debts": debts, "total_payment": sum(d["min_payment"] for d in debts) + extra, "extra": extra}
