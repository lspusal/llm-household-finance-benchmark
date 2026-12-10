from __future__ import annotations

import math
import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


def money(x: float) -> str:
    if abs(x - round(x)) < 1e-9:
        return f"${int(round(x)):,}"
    return f"${x:,.2f}"


def pct(rate: float, decimals: int = 2) -> str:
    return f"{rate * 100:.{decimals}f}%"


def pct_plain(p: float) -> str:
    s = f"{p:.2f}".rstrip("0").rstrip(".")
    return f"{s}%"


def round_to(x: float, step: float) -> float:
    return float(round(x / step) * step)


def round_money_natural(x: float) -> float:
    ax = abs(x)
    if ax < 100:
        step = 1
    elif ax < 1_000:
        step = 5
    elif ax < 10_000:
        step = 10
    elif ax < 100_000:
        step = 50
    else:
        step = 100
    return round_to(x, step)


def round_rate(rate: float, step_pct: float = 0.01) -> float:
    return round(round(rate * 100 / step_pct) * step_pct / 100, 6)


@dataclass
class Calibration:

    raw: dict

    @property
    def quantile_levels(self) -> list[float]:
        return self.raw["quantile_levels"]

    def q(self, quintile: int, key: str) -> list[float]:
        return self.raw["scf2022_by_income_quintile"][str(quintile)][key]

    def sample_between(self, rng: random.Random, quintile: int, key: str, lo_q: float = 0.10,
                       hi_q: float = 0.90) -> float:
        levels = self.quantile_levels
        values = self.q(quintile, key)
        u = rng.uniform(lo_q, hi_q)
        logv = np.log(np.maximum(np.asarray(values, dtype=float), 1.0))
        return float(math.exp(np.interp(u, levels, logv)))

    def rate(self, key: str) -> float:
        return self.raw["fred_rates"][key]["latest_value_pct"] / 100.0


@dataclass
class Household:
    age: int
    annual_income: float
    income_quintile: int

    @property
    def monthly_income(self) -> float:
        return self.annual_income / 12.0

    @property
    def weekly_income(self) -> float:
        return self.annual_income / 52.0

    def to_dict(self) -> dict[str, Any]:
        return {"age": self.age, "annual_income": self.annual_income, "income_quintile": self.income_quintile}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Household:
        return cls(age=int(d["age"]), annual_income=float(d["annual_income"]), income_quintile=int(d["income_quintile"]))


def sample_household(rng: random.Random, calib: Calibration, quintile: int) -> Household:
    hi = 0.75 if quintile == 5 else 0.90
    inc = calib.sample_between(rng, quintile, "income", 0.10, hi)
    inc = max(inc, 12_000.0)
    return Household(age=rng.randint(25, 62), annual_income=round_to(inc, 100), income_quintile=quintile)


@dataclass
class Benchmark:

    decision: dict[str, Any]
    alternatives: dict[str, float] = field(default_factory=dict)
    fallback_regret: float = 0.0
    fallback_rule: str = ""
    max_regret: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskScore:

    valid: bool
    failure: str | None = None
    regret_usd: float | None = None
    optimal: bool | None = None
    constraint_violation: bool = False
    violation_type: str | None = None
    decision_normalized: dict[str, Any] = field(default_factory=dict)
    secondary: dict[str, Any] = field(default_factory=dict)


_LABEL_WORDS = re.compile(r"\b(debt|offer|fund|option|loan|card|account|choice)\b", re.I)


def match_label(value: Any, labels: list[str], aliases: dict[str, str] | None = None) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if aliases:
        low = s.lower()
        hits = {lab for key, lab in aliases.items() if key in low}
        if len(hits) == 1 and not re.search(r"\b[A-D]\b", s):
            return hits.pop()
    t = _LABEL_WORDS.sub(" ", s)
    t = re.sub(r"\(.*?\)", " ", t)
    t = re.sub(r"[^A-Za-z]", " ", t).strip()
    tokens = [tok for tok in t.split() if tok]
    if len(tokens) >= 1 and len(tokens[0]) == 1 and tokens[0].upper() in labels:
        return tokens[0].upper()
    singles = [tok.upper() for tok in tokens if len(tok) == 1 and tok.upper() in labels]
    if len(set(singles)) == 1:
        return singles[0]
    return None


def to_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return float(value)
    s = str(value).strip().lower()
    s = s.replace(",", "").replace("$", "").replace("usd", "").replace("percent", "").replace("%", "").strip()
    m = re.fullmatch(r"[-+]?\d*\.?\d+(e[-+]?\d+)?", s)
    if not m:
        m2 = re.search(r"[-+]?\d*\.?\d+", s)
        if not m2 or len(re.findall(r"[-+]?\d*\.?\d+", s)) != 1:
            return None
        return float(m2.group(0))
    return float(s)


class TaskFamily(ABC):

    name: str = ""
    answer_keys: tuple[str, ...] = ()
    design_cells: tuple[str, ...] = ()

    @abstractmethod
    def generate(self, rng: random.Random, hh: Household, calib: Calibration, cell: str) -> dict:
        pass

    @abstractmethod
    def solve(self, params: dict, hh: Household) -> Benchmark:
        pass

    @abstractmethod
    def facts(self, params: dict, hh: Household) -> str:
        pass

    @abstractmethod
    def assumptions(self, params: dict, hh: Household) -> str:
        pass

    @abstractmethod
    def question(self, params: dict, hh: Household) -> str:
        pass

    @abstractmethod
    def json_format(self, params: dict, hh: Household) -> str:
        pass

    @abstractmethod
    def score(self, params: dict, hh: Household, answer: dict) -> TaskScore:
        pass

    @abstractmethod
    def heuristics(self, params: dict, hh: Household) -> dict[str, dict]:
        pass

    @abstractmethod
    def complexity(self, params: dict, hh: Household) -> dict[str, Any]:
        pass

    @abstractmethod
    def scale(self, params: dict, factor: float) -> dict:
        pass

    def complexity_level(self, params: dict, hh: Household) -> str:
        n = int(self.complexity(params, hh)["n_complications"])
        return "low" if n == 0 else ("medium" if n == 1 else "high")

    def stakes_scale(self, params: dict, hh: Household) -> float:
        return max(self.solve(params, hh).max_regret, 1.0)
