from __future__ import annotations

import json
import re

import pandas as pd

from ..parsing import strip_reasoning

RECOMMEND = (r"(?:recommend(?:ed|ation)?(?:\s+is)?|choose|choosing|go(?:ing)? with|select|pick|opt for|"
             r"best (?:choice|option|fund|offer)(?:\s+(?:is|would be))?|should (?:choose|pick|select|go with|take)|"
             r"is the (?:best|cheapest|optimal|better) (?:choice|option)|winner(?: is)?)")
LABEL_PATTERNS = {
    "loan_choice": re.compile(RECOMMEND + r"[^.\n]{0,40}?\bOffer\s+([A-D])\b|\bOffer\s+([A-D])\b[^.\n]{0,30}?"
                              r"(?:is|would be) (?:the )?(?:best|cheapest|optimal|better|recommended)", re.I),
    "fund_fee": re.compile(RECOMMEND + r"[^.\n]{0,40}?\bFund\s+([A-D])\b|\bFund\s+([A-D])\b[^.\n]{0,30}?"
                           r"(?:is|would be|will leave you with) (?:the )?(?:best|optimal|better|recommended|most)", re.I),
}
SWITCH_PATTERNS = re.compile(r"\b(recommend|should|best|better|choose|go with|advise)\b[^.]{0,80}?\b(transfer|refinanc\w*|keep)\b",
                             re.I)


def prose_before_json(text: str) -> str:
    visible = strip_reasoning(text or "")
    idx = visible.rfind("{")
    return visible[:idx] if idx > 0 else visible


def prose_choice(task: str, text: str) -> str | None:
    prose = prose_before_json(text)
    if task in LABEL_PATTERNS:
        hits = [a or b for a, b in LABEL_PATTERNS[task].findall(prose)]
        return hits[-1].upper() if hits else None
    if task == "refinance":
        hits = SWITCH_PATTERNS.findall(prose[-800:])
        if not hits:
            return None
        word = hits[-1][1].lower()
        return "keep" if word == "keep" else "switch"
    return None


def audit_frame(scores: pd.DataFrame, responses: pd.DataFrame) -> pd.DataFrame:
    d = scores[scores["task"].isin(["loan_choice", "fund_fee", "refinance"]) & scores["valid"]].merge(
        responses[["request_id", "text"]], on="request_id", how="left")
    rows = []
    for r in d.itertuples(index=False):
        dec = json.loads(r.decision_json) if r.decision_json else {}
        if r.task == "refinance":
            json_choice = "keep" if dec.get("decision") == "keep" else "switch"
        else:
            json_choice = dec.get("chosen_offer") or dec.get("chosen_fund")
        pc = prose_choice(r.task, r.text)
        rows.append({"request_id": r.request_id, "model_key": r.model_key, "task": r.task,
                     "json_choice": json_choice, "prose_choice": pc,
                     "comparable": pc is not None, "agree": (pc == json_choice) if pc is not None else None})
    return pd.DataFrame(rows)
