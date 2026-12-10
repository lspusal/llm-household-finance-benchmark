from __future__ import annotations

from .base import TaskFamily
from .debt_avalanche import DebtAvalanche
from .fund_fee import FundFee
from .liquidity_debt import LiquidityDebt
from .loan_choice import LoanChoice
from .refinance import Refinance
from .retirement_match import RetirementMatch

TASKS: dict[str, TaskFamily] = {
    t.name: t
    for t in (DebtAvalanche(), LoanChoice(), Refinance(), RetirementMatch(), FundFee(), LiquidityDebt())
}

__all__ = ["TASKS", "TaskFamily"]
