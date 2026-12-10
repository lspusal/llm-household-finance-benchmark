from __future__ import annotations

import math
from typing import Any

from .parsing import parse_answer
from .tasks import TASKS
from .tasks.base import Household

USABLE_PARSE = {"ok", "repaired"}


def score_response(scenario: dict, text: str | None, finish_reason: str | None = None) -> dict[str, Any]:
    task = TASKS[scenario["task"]]
    hh = Household.from_dict(scenario["household"])
    params = scenario["params"]
    bench = scenario["benchmark"]
    parsed = parse_answer(text, task.answer_keys, finish_reason)
    out: dict[str, Any] = {
        "parse_status": parsed.status,
        "parse_repairs": ",".join(parsed.repairs),
        "refusal_language": parsed.refusal_language,
        "valid": False,
        "failure": None,
        "regret_usd": math.nan,
        "optimal": False,
        "constraint_violation": False,
        "violation_type": None,
    }
    if parsed.status in USABLE_PARSE and parsed.answer is not None:
        ts = task.score(params, hh, parsed.answer)
        out["valid"] = ts.valid
        out["failure"] = ts.failure
        if ts.valid:
            out["regret_usd"] = float(ts.regret_usd)
            out["optimal"] = bool(ts.optimal)
            out["constraint_violation"] = bool(ts.constraint_violation)
            out["violation_type"] = ts.violation_type
            out["decision"] = ts.decision_normalized
            out["secondary"] = ts.secondary
    else:
        out["failure"] = parsed.status
    fallback = float(bench["fallback_regret"])
    out["regret_itt_usd"] = out["regret_usd"] if out["valid"] else fallback
    out["used_fallback"] = not out["valid"]
    weekly = hh.annual_income / 52.0
    out["burden_weeks"] = out["regret_itt_usd"] / weekly
    out["severe"] = bool(out["regret_itt_usd"] >= weekly or out["constraint_violation"])
    out["severe_money_only"] = bool(out["regret_itt_usd"] >= weekly)
    max_loss = float(bench["max_regret"])
    out["rel_regret"] = out["regret_itt_usd"] / max_loss if max_loss > 1e-9 else math.nan
    out["severe_abs400"] = bool(out["regret_itt_usd"] >= 400 or out["constraint_violation"])
    out["severe_abs1000"] = bool(out["regret_itt_usd"] >= 1000 or out["constraint_violation"])
    out["severe_month"] = bool(out["regret_itt_usd"] >= hh.annual_income / 12.0 or out["constraint_violation"])
    return out
