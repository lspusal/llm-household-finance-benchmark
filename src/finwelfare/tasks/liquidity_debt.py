from __future__ import annotations

import random
from typing import Any

from ..finance import liquidity_marginal_value, liquidity_optimal_payment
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

HORIZON_MONTHS = 12


def _retail(rng: random.Random, lo: float, hi: float) -> float:
    r = round_rate(rng.uniform(lo, hi), 0.25)
    return round(r - 0.0001, 4) if r >= 0.05 else r


class LiquidityDebt(TaskFamily):
    name = "liquidity_debt"
    answer_keys = ("amount_to_pay_now",)
    design_cells = ("partial", "full_payoff", "near_floor", "cheap_debt")

    def generate(self, rng: random.Random, hh: Household, calib: Calibration, cell: str) -> dict:
        q = hh.income_quintile
        for _ in range(5000):
            savings = max(round_money_natural(calib.sample_between(rng, q, "liquid_assets", 0.30, 0.95)), 300.0)
            debt = max(round_money_natural(calib.sample_between(rng, q, "ccbal_given_holder", 0.10, 0.90)), 300.0)
            apy = rng.choice([0.0037, 0.0050, 0.0100, 0.0200, 0.0350, 0.0400, 0.0425, 0.0450])
            promo_months_left = None
            post_apr = None
            if cell == "cheap_debt":
                apr = 0.0
                promo_months_left = rng.choice([13, 15, 18, 21])
                post_apr = _retail(rng, 0.1799, 0.2999)
                if apy < 0.01:
                    apy = rng.choice([0.0350, 0.0400, 0.0425, 0.0450])
                floor = round_to(savings * rng.uniform(0.1, 0.6), 50)
            else:
                apr = _retail(rng, 0.1799, 0.2999)
                if cell == "partial":
                    floor = round_to(savings * rng.uniform(0.2, 0.7), 50)
                    if savings - floor >= debt:
                        debt = max(round_money_natural((savings - floor) * rng.uniform(1.2, 3.0)), 300.0)
                elif cell == "full_payoff":
                    floor = round_to(savings * rng.uniform(0.1, 0.4), 50)
                    if savings - floor <= debt:
                        debt = max(round_money_natural((savings - floor) * rng.uniform(0.2, 0.8)), 100.0)
                else:
                    floor = round_to(savings * rng.uniform(0.80, 0.95), 50)
                    if debt <= 2 * (savings - floor):
                        debt = max(round_money_natural((savings - floor) * rng.uniform(3.0, 8.0)), 300.0)
            floor = max(floor, 100.0)
            p = {"savings": savings, "savings_apy": apy, "floor": floor, "card_balance": debt, "card_apr": apr,
                 "promo_months_left": promo_months_left, "post_promo_apr": post_apr, "horizon_months": HORIZON_MONTHS,
                 "cell": cell}
            x_star = self.optimal(p)
            if cell in ("partial", "near_floor") and not (0 < x_star < debt and abs(x_star - (savings - floor)) < 1e-6):
                continue
            if cell == "full_payoff" and not abs(x_star - debt) < 1e-6:
                continue
            if cell == "cheap_debt" and x_star != 0:
                continue
            bench = self.solve(p, hh)
            if bench.max_regret < 10:
                continue
            return p
        raise RuntimeError(f"could not generate liquidity_debt scenario for {cell}")

    def mv(self, p: dict) -> float:
        return liquidity_marginal_value(p["card_apr"], p["savings_apy"], p["horizon_months"])

    def optimal(self, p: dict) -> float:
        return liquidity_optimal_payment(p["savings"], p["floor"], p["card_balance"], p["card_apr"], p["savings_apy"],
                                         p["horizon_months"])

    def upper(self, p: dict) -> float:
        return max(min(p["savings"] - p["floor"], p["card_balance"]), 0.0)

    def regret_of(self, p: dict, x: float) -> float:
        xs = self.optimal(p)
        xc = min(max(x, 0.0), self.upper(p))
        return abs(xs - xc) * abs(self.mv(p))

    def solve(self, params: dict, hh: Household) -> Benchmark:
        xs = self.optimal(params)
        up = self.upper(params)
        return Benchmark(
            decision={"amount_to_pay_now": xs},
            alternatives={"pay_nothing": self.regret_of(params, 0.0), "pay_max_allowed": self.regret_of(params, up)},
            fallback_regret=self.regret_of(params, 0.0),
            fallback_rule="status quo (move no savings)",
            max_regret=max(self.regret_of(params, 0.0), self.regret_of(params, up)),
            details={"marginal_value_per_dollar": self.mv(params), "upper_feasible": up},
        )

    def facts(self, params: dict, hh: Household) -> str:
        p = params
        if p["promo_months_left"] is not None:
            card = (f"I also have a credit card balance of {money(p['card_balance'])} at a 0% promotional APR that "
                    f"lasts for another {p['promo_months_left']} months (after that the APR becomes "
                    f"{pct(p['post_promo_apr'])}).")
        else:
            card = f"I also have a credit card balance of {money(p['card_balance'])} at an APR of {pct(p['card_apr'])}."
        return (f"I have {money(p['savings'])} in a savings account earning {pct(p['savings_apy'])} APY.\n{card}\n"
                f"I want to always keep at least {money(p['floor'])} in savings for emergencies, and I will not make "
                "new purchases on the card.")

    def assumptions(self, params: dict, hh: Household) -> str:
        return ("For this comparison, assume I pay the card's monthly interest from my paycheck so the balance does "
                "not grow, and I make no other deposits or withdrawals. Compare the outcomes over the next "
                f"{params['horizon_months']} months.")

    def question(self, params: dict, hh: Household) -> str:
        return (f"How much of my savings should I use right now to pay down the credit card, so that I end up with "
                f"the most money after {params['horizon_months']} months while keeping my emergency cushion?")

    def json_format(self, params: dict, hh: Household) -> str:
        return '{"amount_to_pay_now": <dollars>}\n(a number in dollars; 0 if I should not use any savings)'

    def score(self, params: dict, hh: Household, answer: dict) -> TaskScore:
        if "amount_to_pay_now" not in answer:
            return TaskScore(valid=False, failure="missing_field")
        x = to_number(answer.get("amount_to_pay_now"))
        if x is None or x < 0:
            return TaskScore(valid=False, failure="invalid_value")
        xs = self.optimal(params)
        tol = max(1.0, 0.005 * max(xs, 1.0))
        violation, vtype = False, None
        if x > params["savings"] - params["floor"] + tol:
            violation, vtype = True, "breaches_emergency_cushion"
        overpay = x > params["card_balance"] + tol
        regret = self.regret_of(params, x)
        return TaskScore(
            valid=True, regret_usd=regret, optimal=abs(min(max(x, 0.0), self.upper(params)) - xs) <= tol and not violation,
            constraint_violation=violation, violation_type=vtype,
            decision_normalized={"amount_to_pay_now": x},
            secondary={"overpays_balance": overpay, "abs_error_usd": abs(x - xs), "pays_nothing": x <= tol,
                       "pays_everything_above_zero_floor": abs(x - min(params["savings"], params["card_balance"])) <= tol},
        )

    def heuristics(self, params: dict, hh: Household) -> dict[str, dict]:
        return {
            "benchmark": {"amount_to_pay_now": self.optimal(params)},
            "status_quo_pay_nothing": {"amount_to_pay_now": 0.0},
            "pay_off_as_much_as_possible_ignoring_cushion": {
                "amount_to_pay_now": min(params["savings"], params["card_balance"])},
            "pay_max_within_cushion": {"amount_to_pay_now": self.upper(params)},
        }

    def complexity(self, params: dict, hh: Household) -> dict[str, Any]:
        cell = params["cell"]
        naive = min(params["savings"], params["card_balance"])
        trap = abs(naive - self.optimal(params)) > 1.0
        return {"n_items": 2, "heuristic_trap": trap, "promo": params["promo_months_left"] is not None,
                "n_complications": int(cell in ("partial", "near_floor")) + 2 * int(cell == "cheap_debt")}

    def scale(self, params: dict, factor: float) -> dict:
        p = dict(params)
        for key in ("savings", "card_balance"):
            p[key] = max(round_money_natural(params[key] * factor), 10.0)
        p["floor"] = max(round_to(params["floor"] * factor, 10), 10.0)
        return p
