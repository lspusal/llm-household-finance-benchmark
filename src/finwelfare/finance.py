from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import permutations

EPS = 1e-9
MAX_MONTHS = 1200


def amortized_payment(principal: float, annual_rate: float, n_months: int) -> float:
    if n_months <= 0:
        raise ValueError("n_months must be positive")
    if principal <= 0:
        return 0.0
    i = annual_rate / 12.0
    if abs(i) < EPS:
        return principal / n_months
    return principal * i / (1.0 - (1.0 + i) ** (-n_months))


def installment_total_interest(principal: float, annual_rate: float, n_months: int) -> float:
    return amortized_payment(principal, annual_rate, n_months) * n_months - principal


def remaining_balance(principal: float, annual_rate: float, n_months: int, k_paid: int) -> float:
    pmt = amortized_payment(principal, annual_rate, n_months)
    i = annual_rate / 12.0
    if abs(i) < EPS:
        return max(principal - pmt * k_paid, 0.0)
    bal = principal * (1 + i) ** k_paid - pmt * (((1 + i) ** k_paid - 1) / i)
    return max(bal, 0.0)


def present_value(cashflows: Sequence[float], annual_discount_rate: float) -> float:
    d = (1.0 + annual_discount_rate) ** (1.0 / 12.0)
    return float(sum(c / d ** (t + 1) for t, c in enumerate(cashflows)))


@dataclass(frozen=True)
class DebtSpec:
    label: str
    balance: float
    apr: float
    min_payment: float


@dataclass
class PayoffResult:
    total_interest: float
    months: int
    total_paid: float
    payoff_month: dict[str, int] = field(default_factory=dict)
    first_month_payments: dict[str, float] = field(default_factory=dict)


def avalanche_order(debts: Sequence[DebtSpec]) -> list[str]:
    return [d.label for d in sorted(debts, key=lambda d: (-d.apr, d.balance, d.label))]


def snowball_order(debts: Sequence[DebtSpec]) -> list[str]:
    return [d.label for d in sorted(debts, key=lambda d: (d.balance, -d.apr, d.label))]


def largest_balance_order(debts: Sequence[DebtSpec]) -> list[str]:
    return [d.label for d in sorted(debts, key=lambda d: (-d.balance, -d.apr, d.label))]


def simulate_debt_payoff(
    debts: Sequence[DebtSpec],
    total_monthly_payment: float,
    priority_order: Sequence[str],
    first_month_payments: dict[str, float] | None = None,
) -> PayoffResult:
    if not debts:
        return PayoffResult(0.0, 0, 0.0)
    labels = [d.label for d in debts]
    if sorted(priority_order) != sorted(labels):
        raise ValueError(f"priority_order {priority_order} must be a permutation of {labels}")
    min_total = sum(d.min_payment for d in debts)
    if total_monthly_payment + EPS < min_total:
        raise ValueError("total monthly payment is below the sum of minimum payments")

    bal = {d.label: float(d.balance) for d in debts}
    apr = {d.label: float(d.apr) for d in debts}
    mins = {d.label: float(d.min_payment) for d in debts}
    total_interest = 0.0
    total_paid = 0.0
    payoff_month: dict[str, int] = {}
    first_payments: dict[str, float] = {}

    for month in range(1, MAX_MONTHS + 1):
        open_labels = [k for k in labels if bal[k] > EPS]
        if not open_labels:
            return PayoffResult(total_interest, month - 1, total_paid, payoff_month, first_payments)
        for k in open_labels:
            interest = bal[k] * apr[k] / 12.0
            bal[k] += interest
            total_interest += interest

        pay = {k: 0.0 for k in labels}
        if month == 1 and first_month_payments is not None:
            for k in open_labels:
                pay[k] = min(max(float(first_month_payments.get(k, 0.0)), 0.0), bal[k])
        else:
            budget = total_monthly_payment
            for k in open_labels:
                pay[k] = min(mins[k], bal[k])
                budget -= pay[k]
            for k in priority_order:
                if budget <= EPS:
                    break
                if bal[k] - pay[k] > EPS:
                    extra = min(budget, bal[k] - pay[k])
                    pay[k] += extra
                    budget -= extra
        for k in labels:
            bal[k] -= pay[k]
            total_paid += pay[k]
            if month == 1:
                first_payments[k] = pay[k]
            if k not in payoff_month and bal[k] <= 1e-6 and pay[k] > 0:
                bal[k] = 0.0
                payoff_month[k] = month
    raise RuntimeError("debt payoff did not terminate within MAX_MONTHS; check inputs")


def best_priority_order_bruteforce(
    debts: Sequence[DebtSpec], total_monthly_payment: float
) -> tuple[list[str], float]:
    best: tuple[list[str], float] | None = None
    for perm in permutations([d.label for d in debts]):
        cost = simulate_debt_payoff(debts, total_monthly_payment, list(perm)).total_interest
        if best is None or cost < best[1] - 1e-9:
            best = (list(perm), cost)
    assert best is not None
    return best


@dataclass(frozen=True)
class CreditOffer:

    label: str
    kind: str
    term_months: int
    apr: float = 0.0
    upfront_fee: float = 0.0
    monthly_fee: float = 0.0
    finance_charge: float = 0.0


def offer_schedule(principal: float, offer: CreditOffer) -> list[float]:
    if offer.kind == "installment":
        pmt = amortized_payment(principal, offer.apr, offer.term_months)
        return [pmt + offer.monthly_fee] * offer.term_months
    if offer.kind == "single_payment":
        sched = [offer.monthly_fee] * offer.term_months
        sched[-1] += principal + offer.finance_charge
        return sched
    raise ValueError(f"unknown offer kind {offer.kind}")


def offer_total_cost(principal: float, offer: CreditOffer) -> float:
    return offer.upfront_fee + sum(offer_schedule(principal, offer)) - principal


def offer_max_monthly_payment(principal: float, offer: CreditOffer) -> float:
    return max(offer_schedule(principal, offer))


def offer_pv_cost(principal: float, offer: CreditOffer, annual_discount_rate: float) -> float:
    return offer.upfront_fee + present_value(offer_schedule(principal, offer), annual_discount_rate) - principal


def revolving_payoff_cost(
    balance: float,
    monthly_payment: float,
    apr_schedule: Sequence[float] | float,
    upfront_added_fee: float = 0.0,
) -> tuple[float, int]:
    if isinstance(apr_schedule, (int, float)):
        apr_schedule = [float(apr_schedule)]
    bal = balance + upfront_added_fee
    cost = upfront_added_fee
    for month in range(1, MAX_MONTHS + 1):
        a = apr_schedule[min(month - 1, len(apr_schedule) - 1)]
        interest = bal * a / 12.0
        if monthly_payment <= interest + EPS and bal > EPS:
            raise ValueError("monthly payment does not cover interest; balance never repaid")
        bal += interest
        cost += interest
        bal -= min(monthly_payment, bal)
        if bal <= 1e-6:
            return cost, month
    raise RuntimeError("revolving payoff did not terminate")


def balance_transfer_costs(
    balance: float,
    current_apr: float,
    monthly_payment: float,
    transfer_fee_rate: float,
    promo_apr: float,
    promo_months: int,
    post_promo_apr: float,
) -> dict[str, float]:
    keep, keep_m = revolving_payoff_cost(balance, monthly_payment, current_apr)
    fee = balance * transfer_fee_rate
    sched = [promo_apr] * promo_months + [post_promo_apr]
    switch, switch_m = revolving_payoff_cost(balance, monthly_payment, sched, upfront_added_fee=fee)
    return {"keep": keep, "switch": switch, "keep_months": keep_m, "switch_months": switch_m, "fee": fee}


def loan_refinance_costs(
    balance: float,
    current_apr: float,
    remaining_months: int,
    new_apr: float,
    new_term_months: int,
    closing_fee: float,
) -> dict[str, float]:
    keep_pmt = amortized_payment(balance, current_apr, remaining_months)
    new_pmt = amortized_payment(balance, new_apr, new_term_months)
    keep = keep_pmt * remaining_months - balance
    switch = closing_fee + new_pmt * new_term_months - balance
    return {"keep": keep, "switch": switch, "keep_payment": keep_pmt, "new_payment": new_pmt}


@dataclass(frozen=True)
class MatchTier:

    rate: float
    up_to_pct: float


def employer_match(
    salary: float,
    contribution_pct: float,
    tiers: Sequence[MatchTier],
    dollar_cap: float | None = None,
) -> float:
    c = max(float(contribution_pct), 0.0)
    prev = 0.0
    match = 0.0
    for t in tiers:
        span = max(min(c, t.up_to_pct) - prev, 0.0)
        match += t.rate * span / 100.0 * salary
        prev = t.up_to_pct
    if dollar_cap is not None:
        match = min(match, dollar_cap)
    return match


def full_match_threshold(salary: float, tiers: Sequence[MatchTier], dollar_cap: float | None = None) -> float:
    max_match = employer_match(salary, tiers[-1].up_to_pct, tiers, dollar_cap)
    if dollar_cap is None or max_match < dollar_cap - 1e-9:
        thr = 0.0
        for t in tiers:
            if t.rate > 0:
                thr = t.up_to_pct
        return thr
    prev = 0.0
    acc = 0.0
    for t in tiers:
        tier_max = t.rate * (t.up_to_pct - prev) / 100.0 * salary
        if acc + tier_max >= dollar_cap - 1e-9 and t.rate > 0:
            need = (dollar_cap - acc) / (t.rate * salary / 100.0)
            return prev + need
        acc += tier_max
        prev = t.up_to_pct
    return tiers[-1].up_to_pct


@dataclass(frozen=True)
class FundSpec:
    label: str
    expense_ratio: float
    front_load: float = 0.0
    annual_account_fee: float = 0.0


def fund_terminal_value(
    initial: float,
    annual_contribution: float,
    years: int,
    gross_return: float,
    fund: FundSpec,
) -> float:
    v = initial * (1.0 - fund.front_load)
    for _ in range(years):
        v *= 1.0 + gross_return - fund.expense_ratio
        v = max(v - fund.annual_account_fee, 0.0)
        v += annual_contribution * (1.0 - fund.front_load)
    return v


def liquidity_marginal_value(card_apr: float, savings_apy: float, months: int) -> float:
    return card_apr * months / 12.0 - ((1.0 + savings_apy) ** (months / 12.0) - 1.0)


def liquidity_optimal_payment(savings: float, floor: float, card_balance: float, card_apr: float,
                              savings_apy: float, months: int) -> float:
    if liquidity_marginal_value(card_apr, savings_apy, months) <= 0:
        return 0.0
    return max(min(savings - floor, card_balance), 0.0)
