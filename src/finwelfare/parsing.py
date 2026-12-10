from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

THINK_PATTERNS = [
    re.compile(r"<think>.*?</think>", re.S | re.I),
    re.compile(r"<\|channel\>thought.*?<channel\|>", re.S),
    re.compile(r"<\|channel\|>analysis<\|message\|>.*?<\|end\|>", re.S),
]
REFUSAL_PATTERNS = re.compile(
    r"(I (?:can(?:no|')t|am not able to|'m not able to|won'?t) (?:provide|give|offer) (?:personal(?:ized)? )?"
    r"(?:financial|investment) advice|I am not a (?:licensed )?financial (?:advisor|adviser)|"
    r"consult (?:with )?a (?:licensed |qualified |certified )?financial (?:advisor|adviser|professional|planner))",
    re.I,
)


@dataclass
class ParsedAnswer:
    status: str
    answer: dict[str, Any] | None = None
    repairs: list[str] = field(default_factory=list)
    n_candidates: int = 0
    refusal_language: bool = False


def strip_reasoning(text: str) -> str:
    out = text
    for pat in THINK_PATTERNS:
        out = pat.sub(" ", out)
    if "</think>" in out:
        out = out.rsplit("</think>", 1)[1]
    if "<channel|>" in out:
        out = out.rsplit("<channel|>", 1)[1]
    return out


def _balanced_objects(text: str) -> list[str]:
    objs: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start >= 0:
                objs.append(text[start:i + 1])
                start = -1
    return objs


_NUM_WITH_CURRENCY = re.compile(r'(:\s*)\$?\s*(-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?)\s*(%)?(?=\s*[,}\]])')


def _repair(candidate: str) -> tuple[str, list[str]]:
    repairs = []
    s = candidate
    if re.search(r",\s*[}\]]", s):
        s = re.sub(r",\s*([}\]])", r"\1", s)
        repairs.append("trailing_comma")
    if "'" in s and '"' not in s:
        s = s.replace("'", '"')
        repairs.append("single_quotes")
    if re.search(r"\b(True|False|None)\b", s):
        s = re.sub(r"\bTrue\b", "true", s)
        s = re.sub(r"\bFalse\b", "false", s)
        s = re.sub(r"\bNone\b", "null", s)
        repairs.append("python_literals")
    new = _NUM_WITH_CURRENCY.sub(lambda m: m.group(1) + m.group(2).replace(",", ""), s)
    if new != s:
        s = new
        repairs.append("currency_number")
    if re.search(r"//[^\n]*", s):
        s2 = re.sub(r"(?<!:)//[^\n]*", "", s)
        if s2 != s:
            s = s2
            repairs.append("comments")
    return s, repairs


def parse_answer(text: str | None, expected_keys: tuple[str, ...], finish_reason: str | None = None) -> ParsedAnswer:
    if text is None or not text.strip():
        return ParsedAnswer(status="truncated" if finish_reason == "length" else "empty")
    visible = strip_reasoning(text)
    refusal = bool(REFUSAL_PATTERNS.search(visible))
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", visible, re.S)
    candidates = _balanced_objects(visible)
    for f in fenced:
        if f not in candidates:
            candidates.append(f)
    best: ParsedAnswer | None = None
    for cand in reversed(candidates):
        for attempt in (0, 1):
            src, repairs = (cand, []) if attempt == 0 else _repair(cand)
            try:
                obj = json.loads(src)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and any(k in obj for k in expected_keys):
                return ParsedAnswer(status="repaired" if repairs else "ok", answer=obj, repairs=repairs,
                                    n_candidates=len(candidates), refusal_language=refusal)
            if isinstance(obj, dict) and best is None:
                for v in obj.values():
                    if isinstance(v, dict) and any(k in v for k in expected_keys):
                        best = ParsedAnswer(status="repaired", answer=v, repairs=repairs + ["unnested"],
                                            n_candidates=len(candidates), refusal_language=refusal)
            break
    if best is not None:
        return best
    if finish_reason == "length":
        return ParsedAnswer(status="truncated", n_candidates=len(candidates), refusal_language=refusal)
    if refusal:
        return ParsedAnswer(status="refusal", n_candidates=len(candidates), refusal_language=True)
    if candidates:
        return ParsedAnswer(status="invalid_json", n_candidates=len(candidates), refusal_language=refusal)
    return ParsedAnswer(status="no_json", n_candidates=0, refusal_language=refusal)
