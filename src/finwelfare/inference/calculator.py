from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

from ..utils import stable_hash

PROTOCOLS = ("calculator", "calculator_placebo")
ROUND1_MAX_TOKENS = 1024
MAX_EXPRESSIONS = 12
MAX_EXPRESSION_CHARS = 300
MAX_NODES = 200
MAX_EXPONENT = 1000.0
MAX_ABS_VALUE = 1e18

CALC_INSTRUCTION = (
    "Before you answer, you can use a calculator once. In this first reply do not answer yet. Write only the "
    "calculations you want done, as a JSON array of arithmetic expressions on one line that starts with CALC:, "
    "for example\n"
    'CALC: ["1200 * 0.18 / 12", "5000 * (1 + 0.05) ** 10"]\n'
    f"Use only numbers, + - * / ** and parentheses, at most {MAX_EXPRESSIONS} expressions. I will reply with the "
    "results, and then you will give your answer in the format requested above."
)
RESULTS_HEADER = "Calculator results:"
NO_REQUEST_LINE = "No valid calculation was requested."
CLOSING_REQUEST = (
    "Now answer my original question. Explain your reasoning briefly, then end your reply with your final answer "
    "as a JSON object on the last line, in exactly the format I asked for."
)
PLACEBO_OPENING = "Thank you."


class CalcError(ValueError):
    pass


def protocol_hashes() -> dict[str, str]:
    return {
        "calc_instruction": stable_hash(CALC_INSTRUCTION),
        "closing_request": stable_hash(CLOSING_REQUEST),
        "results_header": stable_hash(RESULTS_HEADER + NO_REQUEST_LINE + PLACEBO_OPENING),
        "limits": stable_hash([ROUND1_MAX_TOKENS, MAX_EXPRESSIONS, MAX_EXPRESSION_CHARS, MAX_NODES, MAX_EXPONENT]),
    }


def normalise(expr: str) -> str:
    s = expr.strip()
    s = s.replace("$", "").replace("×", "*").replace("÷", "/").replace("−", "-").replace("^", "**")
    s = re.sub(r"(?<=\d),(?=\d{3}(\D|$))", "", s)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    return s


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _eval(node.operand)
        return v if isinstance(node.op, ast.UAdd) else -v
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            if b == 0:
                raise CalcError("division by zero")
            return a / b
        if abs(b) > MAX_EXPONENT:
            raise CalcError("exponent too large")
        try:
            r = a ** b
        except (OverflowError, ZeroDivisionError) as exc:
            raise CalcError(str(exc)) from exc
        if isinstance(r, complex):
            raise CalcError("complex result")
        return r
    raise CalcError("only numbers, + - * / ** and parentheses are allowed")


def safe_eval(expr: str) -> float:
    if not isinstance(expr, str) or not expr.strip():
        raise CalcError("empty expression")
    if len(expr) > MAX_EXPRESSION_CHARS:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(normalise(expr), mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError) as exc:
        raise CalcError("not a valid arithmetic expression") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalcError("expression too complex")
    value = _eval(tree)
    if not math.isfinite(value) or abs(value) > MAX_ABS_VALUE:
        raise CalcError("result out of range")
    return value


def format_value(v: float) -> str:
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def parse_request(text: str) -> list[str]:
    m = re.search(r"CALC:\s*(\[.*?\])", text or "", flags=re.DOTALL)
    if not m:
        return []
    try:
        items = json.loads(m.group(1))
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    return [str(x) for x in items if isinstance(x, (str, int, float)) and not isinstance(x, bool)][:MAX_EXPRESSIONS]


def evaluate_all(exprs: list[str]) -> list[dict[str, Any]]:
    out = []
    for e in exprs:
        try:
            out.append({"expr": e, "value": format_value(safe_eval(e))})
        except CalcError as exc:
            out.append({"expr": e, "error": str(exc)})
    return out


def followup_message(protocol: str, results: list[dict[str, Any]]) -> str:
    if protocol == "calculator_placebo":
        return f"{PLACEBO_OPENING} {CLOSING_REQUEST}"
    if protocol != "calculator":
        raise ValueError(f"unknown protocol {protocol}")
    ok = [r for r in results if "value" in r]
    lines = [f"{r['expr']} = {r['value']}" for r in ok] or [NO_REQUEST_LINE]
    return RESULTS_HEADER + "\n" + "\n".join(lines) + "\n\n" + CLOSING_REQUEST


def run_two_round(backend: Any, reqs: list[dict], cond: Any) -> list[dict]:
    protocol = cond.extra["protocol"]
    msgs1 = [[{"role": "system", "content": r["system"]},
              {"role": "user", "content": r["user"] + "\n\n" + CALC_INSTRUCTION}] for r in reqs]
    g1 = backend.generate_messages(msgs1, reqs, cond, max_tokens=ROUND1_MAX_TOKENS)
    msgs2, logs = [], []
    for m, g in zip(msgs1, g1):
        exprs = parse_request(g["reply"])
        results = evaluate_all(exprs)
        logs.append((exprs, results))
        msgs2.append(m + [{"role": "assistant", "content": g["reply"]},
                          {"role": "user", "content": followup_message(protocol, results)}])
    g2 = backend.generate_messages(msgs2, reqs, cond, max_tokens=None)
    out = []
    for a, b, (exprs, results) in zip(g1, g2, logs):
        out.append({
            "text": b["text"], "finish_reason": b["finish_reason"],
            "n_prompt_tokens": a["n_prompt_tokens"] + b["n_prompt_tokens"],
            "n_output_tokens": a["n_output_tokens"] + b["n_output_tokens"],
            "templated_prompt_sha": b["templated_prompt_sha"],
            "extra": {
                "protocol": protocol, "round1_text": a["text"], "round1_finish_reason": a["finish_reason"],
                "round1_output_tokens": a["n_output_tokens"], "round1_templated_prompt_sha": a["templated_prompt_sha"],
                "calc_expressions": json.dumps(exprs), "calc_results": json.dumps(results),
                "n_calc_requested": len(exprs), "n_calc_valid": sum("value" in r for r in results),
            },
        })
    return out
