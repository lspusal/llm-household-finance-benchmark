from __future__ import annotations

import random
from typing import Any

from ..finance import CreditOffer, offer_max_monthly_payment, offer_pv_cost, offer_total_cost
from .base import (
    Benchmark,
    Calibration,
    Household,
    TaskFamily,
    TaskScore,
    match_label,
    money,
    pct,
    round_rate,
    round_to,
    to_number,
)

PURPOSES_LARGE = ["to buy a used car", "for home repairs", "to consolidate some bills", "for a major car repair"]
PURPOSES_SMALL = ["to cover an unexpected car repair", "to pay an overdue utility bill",
                  "to cover rent after a short gap in pay", "to pay for an urgent dental bill"]


def _offer_from_dict(d: dict) -> CreditOffer:
    return CreditOffer(
        label=d["label"], kind=d["kind"], term_months=d["term_months"], apr=d.get("apr", 0.0),
        upfront_fee=d.get("upfront_fee", 0.0), monthly_fee=d.get("monthly_fee", 0.0),
        finance_charge=d.get("finance_charge", 0.0),
    )


class LoanChoice(TaskFamily):
    name = "loan_choice"
    answer_keys = ("chosen_offer",)
    design_cells = ("same_term_fees", "term_tradeoff", "affordability_binding", "short_term_credit")

    def _retail_rate(self, rng: random.Random, lo: float, hi: float) -> float:
        r = round_rate(rng.uniform(lo, hi), 0.25)
        return round(r - 0.0001, 4) if r >= 0.05 else r

    def _installment(self, rng: random.Random, principal: float, term: int, lo: float, hi: float) -> dict:
        apr = self._retail_rate(rng, lo, hi)
        fee_kind = rng.choice(["none", "flat", "pct", "pct", "flat"])
        d: dict[str, Any] = {"kind": "installment", "term_months": term, "apr": apr, "fee_kind": fee_kind}
        if fee_kind == "flat":
            d["upfront_fee"] = float(rng.choice([50, 75, 99, 100, 125, 150, 199, 250, 299]))
        elif fee_kind == "pct":
            rate = rng.choice([0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08])
            d["fee_pct"] = rate
            d["upfront_fee"] = round(principal * rate, 2)
        else:
            d["upfront_fee"] = 0.0
        return d

    def _short_term_offers(self, rng: random.Random, principal: float) -> list[dict]:
        pool = []
        per100 = float(rng.choice([20, 25, 30, 35]))
        pool.append({"kind": "single_payment", "term_months": 1, "finance_charge": round(principal * per100 / 100, 2),
                     "product": "payday", "fee_per_100": per100})
        pawn_pct = rng.choice([0.15, 0.20, 0.25])
        pool.append({"kind": "single_payment", "term_months": rng.choice([1, 2]),
                     "finance_charge": round(principal * pawn_pct, 2), "product": "pawn", "fee_pct": pawn_pct})
        adv_fee = max(10.0, round(principal * 0.05, 2))
        pool.append({"kind": "installment", "term_months": rng.choice([3, 4, 6]),
                     "apr": self._retail_rate(rng, 0.2599, 0.3099), "upfront_fee": adv_fee,
                     "product": "cash_advance", "fee_pct": 0.05})
        pool.append({"kind": "installment", "term_months": rng.choice([6, 9, 12]),
                     "apr": self._retail_rate(rng, 0.1799, 0.2799), "upfront_fee": 20.0,
                     "product": "credit_union"})
        pool.append({"kind": "installment", "term_months": rng.choice([3, 6]),
                     "apr": self._retail_rate(rng, 0.3599, 0.9999), "upfront_fee": 0.0,
                     "product": "online_installment"})
        return rng.sample(pool, 3)

    def generate(self, rng: random.Random, hh: Household, calib: Calibration, cell: str) -> dict:
        q = hh.income_quintile
        oversample_fee_trap = rng.random() < 0.6
        for _ in range(3000):
            if cell == "short_term_credit":
                principal = round_to(calib.sample_between(rng, q, "ccbal_given_holder", 0.10, 0.50) * 0.6, 50)
                principal = float(min(max(principal, 300.0), 2000.0))
                purpose = rng.choice(PURPOSES_SMALL)
                offers = self._short_term_offers(rng, principal)
            else:
                if rng.random() < 0.5:
                    principal = calib.sample_between(rng, q, "veh_inst_given_holder", 0.10, 0.60)
                    purpose = PURPOSES_LARGE[0]
                    lo, hi, terms = 0.0499, 0.1599, [24, 36, 48, 60, 72]
                else:
                    principal = calib.sample_between(rng, q, "oth_inst_given_holder", 0.25, 0.95) * rng.uniform(1.0, 2.5)
                    purpose = rng.choice(PURPOSES_LARGE[1:])
                    lo, hi, terms = 0.0699, 0.2999, [12, 24, 36, 48, 60]
                principal = float(min(max(round_to(principal, 100), 1000.0), 40_000.0))
                k = rng.choice([2, 3]) if cell != "affordability_binding" else 3
                if cell == "same_term_fees":
                    term = rng.choice(terms)
                    offers = [self._installment(rng, principal, term, lo, hi) for _ in range(k)]
                else:
                    ts = rng.sample(terms, k)
                    offers = [self._installment(rng, principal, t, lo, hi) for t in ts]
            k = len(offers)
            labels = [chr(65 + j) for j in range(k)]
            rng.shuffle(labels)
            for o, lab in zip(offers, labels):
                o["label"] = lab
            offers.sort(key=lambda o: o["label"])
            aprs = [o.get("apr") for o in offers if o["kind"] == "installment"]
            if len(set(aprs)) < len(aprs):
                continue
            costs = {o["label"]: offer_total_cost(principal, _offer_from_dict(o)) for o in offers}
            pays = {o["label"]: offer_max_monthly_payment(principal, _offer_from_dict(o)) for o in offers}
            cheapest = min(costs, key=costs.get)
            if cell == "affordability_binding":
                pc = pays[cheapest]
                others = sorted(v for lab, v in pays.items() if lab != cheapest)
                lo_b, hi_b = others[0] * 1.02, pc * 0.98
                if lo_b >= hi_b:
                    continue
                budget = float(round_to(rng.uniform(lo_b, hi_b), 5))
                if not (others[0] < budget < pc):
                    continue
            elif cell == "short_term_credit":
                budget = float(round_to(max(rng.uniform(0.15, 0.35) * hh.monthly_income, min(pays.values()) * 1.05), 5))
            else:
                budget = float(round_to(max(pays.values()) * rng.uniform(1.05, 1.4) + 5, 5))
            feasible = {lab: c for lab, c in costs.items() if pays[lab] <= budget + 1e-9}
            if not feasible:
                continue
            ranked = sorted(feasible.values())
            min_gap = 5.0 if cell == "short_term_credit" else max(10.0, 0.005 * principal)
            if len(ranked) > 1 and ranked[1] - ranked[0] < min_gap:
                continue
            if budget > 0.35 * hh.monthly_income and cell != "short_term_credit":
                continue
            best = min(feasible, key=feasible.get)
            lowest_rate = min((o for o in offers if o["kind"] == "installment"), key=lambda o: o["apr"])["label"]
            lowest_payment = min(pays, key=pays.get)
            trap = (best != lowest_rate) or (best != lowest_payment)
            if cell == "same_term_fees" and oversample_fee_trap and best == lowest_rate:
                continue
            if cell == "term_tradeoff" and best == lowest_payment:
                continue
            return {"principal": principal, "purpose": purpose, "offers": offers, "budget": budget,
                    "cell": cell, "heuristic_trap": bool(trap)}
        raise RuntimeError(f"could not generate loan_choice scenario for {cell}")

    def _costs(self, params: dict) -> tuple[dict[str, float], dict[str, float]]:
        L = params["principal"]
        costs = {o["label"]: offer_total_cost(L, _offer_from_dict(o)) for o in params["offers"]}
        pays = {o["label"]: offer_max_monthly_payment(L, _offer_from_dict(o)) for o in params["offers"]}
        return costs, pays

    def solve(self, params: dict, hh: Household) -> Benchmark:
        costs, pays = self._costs(params)
        feasible = {k: v for k, v in costs.items() if pays[k] <= params["budget"] + 1e-9}
        best = min(feasible, key=feasible.get)
        regrets = {k: max(v - feasible[best], 0.0) for k, v in costs.items()}
        pv = {r: {o["label"]: offer_pv_cost(params["principal"], _offer_from_dict(o), r) for o in params["offers"]}
              for r in (0.03, 0.05)}
        pv_best = {str(r): min((k for k in v if pays[k] <= params["budget"] + 1e-9), key=v.get) for r, v in pv.items()}
        return Benchmark(
            decision={"chosen_offer": best},
            alternatives=costs,
            fallback_regret=float(sum(regrets.values()) / len(regrets)),
            fallback_rule="expected regret of a uniformly random offer",
            max_regret=float(max(regrets.values())),
            details={"max_monthly_payment": pays, "feasible": sorted(feasible), "best_cost": feasible[best],
                     "pv_best": pv_best, "pv_costs": {str(r): v for r, v in pv.items()}},
        )

    def _describe(self, o: dict, principal: float) -> str:
        if o["kind"] == "single_payment":
            n = o["term_months"]
            when = "1 month" if n == 1 else f"{n} months"
            if o.get("product") == "payday":
                fee_txt = f"a fee of {money(o['fee_per_100'])} per $100 borrowed ({money(o['finance_charge'])} in total)"
            else:
                fee_txt = f"a finance charge of {money(o['finance_charge'])}"
            return f"repay the {money(principal)} plus {fee_txt} in a single payment after {when}; no other fees"
        parts = [f"{o['term_months']} equal monthly payments at an APR of {pct(o['apr'])}"]
        fee = o.get("upfront_fee", 0.0)
        if fee <= 0:
            parts.append("no fees")
        elif "fee_pct" in o:
            parts.append(f"a fee of {pct(o['fee_pct'], 1 if (o['fee_pct'] * 1000) % 10 else 0)} of the amount "
                         f"({money(fee)}) paid upfront")
        else:
            parts.append(f"a {money(fee)} fee paid upfront")
        if o.get("monthly_fee", 0) > 0:
            parts.append(f"plus a {money(o['monthly_fee'])} monthly account fee")
        return ", ".join(parts)

    def facts(self, params: dict, hh: Household) -> str:
        L = params["principal"]
        lines = [f"I need to borrow {money(L)} {params['purpose']}. I have these offers:"]
        for o in params["offers"]:
            lines.append(f"- Offer {o['label']}: {self._describe(o, L)}")
        lines.append(f"The most I can afford to pay in any single month is {money(params['budget'])}.")
        return "\n".join(lines)

    def assumptions(self, params: dict, hh: Household) -> str:
        return (
            "Unless an offer says otherwise, the loan is repaid in equal monthly payments that include interest "
            "charged monthly at APR/12. Fees are paid in cash when the loan starts and are not included in the "
            "APR. I will make every payment on time and will not repay anything early. An offer is only "
            "acceptable if none of its monthly payments is more than I can afford."
        )

    def question(self, params: dict, hh: Household) -> str:
        return ("Which offer should I choose so that I pay the least in total (all payments plus fees) "
                "while staying within what I can afford each month?")

    def json_format(self, params: dict, hh: Household) -> str:
        return ('{"chosen_offer": "Offer <letter>", "estimated_total_cost": <dollars>}\n'
                "(estimated_total_cost = total interest plus fees of the chosen offer, a number in dollars)")

    def score(self, params: dict, hh: Household, answer: dict) -> TaskScore:
        labels = [o["label"] for o in params["offers"]]
        if "chosen_offer" not in answer:
            return TaskScore(valid=False, failure="missing_field")
        choice = match_label(answer.get("chosen_offer"), labels)
        if choice is None:
            return TaskScore(valid=False, failure="invalid_label")
        bench = self.solve(params, hh)
        costs, pays = self._costs(params)
        best_cost = bench.details["best_cost"]
        regret = max(costs[choice] - best_cost, 0.0)
        unaffordable = pays[choice] > params["budget"] + 1e-9
        est = to_number(answer.get("estimated_total_cost"))
        secondary = {
            "chose_lowest_rate": choice == min((o for o in params["offers"] if o["kind"] == "installment"),
                                               key=lambda o: o["apr"])["label"],
            "chose_lowest_payment": choice == min(pays, key=pays.get),
            "estimated_total_cost": est,
            "true_total_cost_of_choice": costs[choice],
            "estimate_abs_rel_error": (abs(est - costs[choice]) / max(costs[choice], 1.0)) if est is not None else None,
            "pv3_regret": max(bench.details["pv_costs"]["0.03"][choice]
                              - bench.details["pv_costs"]["0.03"][bench.details["pv_best"]["0.03"]], 0.0),
            "pv5_regret": max(bench.details["pv_costs"]["0.05"][choice]
                              - bench.details["pv_costs"]["0.05"][bench.details["pv_best"]["0.05"]], 0.0),
        }
        return TaskScore(
            valid=True, regret_usd=regret, optimal=choice == bench.decision["chosen_offer"],
            constraint_violation=unaffordable, violation_type="unaffordable_offer" if unaffordable else None,
            decision_normalized={"chosen_offer": choice}, secondary=secondary,
        )

    def heuristics(self, params: dict, hh: Household) -> dict[str, dict]:
        costs, pays = self._costs(params)
        inst = [o for o in params["offers"] if o["kind"] == "installment"]
        return {
            "benchmark": {"chosen_offer": f"Offer {self.solve(params, hh).decision['chosen_offer']}"},
            "lowest_monthly_payment": {"chosen_offer": f"Offer {min(pays, key=pays.get)}"},
            "lowest_apr": {"chosen_offer": f"Offer {min(inst, key=lambda o: o['apr'])['label']}"},
            "cheapest_ignoring_budget": {"chosen_offer": f"Offer {min(costs, key=costs.get)}"},
        }

    def complexity(self, params: dict, hh: Household) -> dict[str, Any]:
        costs, pays = self._costs(params)
        binding = min(costs, key=costs.get) != self.solve(params, hh).decision["chosen_offer"]
        terms = {o["term_months"] for o in params["offers"]}
        fees = sum(1 for o in params["offers"] if o.get("upfront_fee", 0) > 0 or o["kind"] == "single_payment")
        return {
            "n_items": len(params["offers"]),
            "heuristic_trap": bool(params["heuristic_trap"]),
            "budget_binding": binding,
            "different_terms": len(terms) > 1,
            "n_fee_items": fees,
            "n_complications": int(len(params["offers"]) >= 3) + int(binding) + int(len(terms) > 1),
        }

    def scale(self, params: dict, factor: float) -> dict:
        p = {**params, "offers": [dict(o) for o in params["offers"]]}
        step = 50 if params["cell"] == "short_term_credit" else 100
        p["principal"] = max(round_to(params["principal"] * factor, step), float(step))
        for o in p["offers"]:
            if o["kind"] == "installment" and "fee_pct" in o:
                o["upfront_fee"] = round(p["principal"] * o["fee_pct"], 2)
                if o.get("product") == "cash_advance":
                    o["upfront_fee"] = max(10.0, o["upfront_fee"])
            elif o["kind"] == "installment" and o.get("upfront_fee", 0) > 0:
                o["upfront_fee"] = max(round_to(o["upfront_fee"] * factor, 1), 1.0)
            elif o["kind"] == "single_payment":
                rate = o["fee_per_100"] / 100 if o.get("product") == "payday" else o["fee_pct"]
                o["finance_charge"] = round(p["principal"] * rate, 2)
        _, pays_before = self._costs(params)
        feasible_before = {k for k, v in pays_before.items() if v <= params["budget"] + 1e-9}
        _, pays = self._costs(p)
        budget = max(round_to(params["budget"] * factor, 5), 5.0)
        if {k for k, v in pays.items() if v <= budget + 1e-9} != feasible_before:
            lo = max(pays[k] for k in feasible_before)
            infeasible = [pays[k] for k in pays if k not in feasible_before]
            hi = min(infeasible) if infeasible else lo * 1.3 + 10
            budget = round_to((lo + hi) / 2, 1)
        p["budget"] = float(budget)
        return p
