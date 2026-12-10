#!/usr/bin/env python3
from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

import yaml

from finwelfare.analysis.data import TASK_LABELS, TASK_ORDER
from finwelfare.prompts import SYSTEM_PROMPTS, TEMPLATES

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "report" / "generated"
BENCH = ROOT / "data" / "synthetic" / "benchmark_v1"


def tex_verbatim_block(text: str) -> str:
    esc = (text.replace("\\", r"\textbackslash{}").replace("{", r"\{").replace("}", r"\}")
           .replace("$", r"\$").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
           .replace("_", r"\_").replace("^", r"\^{}").replace("~", r"\~{}")
           .replace("<", r"\textless{}").replace(">", r"\textgreater{}"))
    lines = esc.split("\n")
    body = r"\\ ".join(line if line.strip() else r"\mbox{}" for line in lines)
    return (r"\begin{center}\fbox{\begin{minipage}{0.95\textwidth}\scriptsize\ttfamily\raggedright "
            + body + r"\end{minipage}}\end{center}")


def _tt_json(obj) -> str:
    txt = json.dumps(obj).replace("_", "\\_").replace("{", "\\{").replace("}", "\\}")
    return txt.replace(", ", ",\\allowbreak{} ").replace(": ", ":\\allowbreak{} ")


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    prompts = [json.loads(line) for line in gzip.open(BENCH / "prompts" / "dev_P1S0.jsonl.gz")]
    scen = {json.loads(line)["scenario_id"]: json.loads(line) for line in gzip.open(BENCH / "scenarios_dev.jsonl.gz")}
    out = []
    for task in TASK_ORDER:
        p = next(r for r in prompts if r["task"] == task and r["variant_id"] == "neutral")
        s = scen[p["scenario_id"]]
        dec = s["benchmark"]["decision"]
        dec = {k: v for k, v in dec.items() if k != "payments_this_month"}
        out.append(f"\\paragraph{{{TASK_LABELS[task]}}} Development-split scenario \\texttt{{{p['base_id'].replace('_', chr(92) + '_')}}}; "
                   f"benchmark decision: \\texttt{{{_tt_json(dec)}}}.")
        out.append(tex_verbatim_block(p["user"]))
    (GEN / "appendix_examples.tex").write_text("\n\n".join(out) + "\n")

    base = [json.loads(line) for line in gzip.open(BENCH / "base_test.jsonl.gz")]
    sc_test = [json.loads(line) for line in gzip.open(BENCH / "scenarios_test.jsonl.gz")]
    trap = {(s["task"], s["design_cell"]): [] for s in sc_test if s["variant_id"] == "neutral"}
    for s in sc_test:
        if s["variant_id"] == "neutral":
            trap[(s["task"], s["design_cell"])].append(s["heuristic_trap"])
    cnt = Counter((b["task"], b["design_cell"]) for b in base)
    rows = [r"\begin{table}[h]", r"\centering", r"\caption{Design cells of the confirmatory benchmark.}",
            r"\label{tab:cells}", r"\footnotesize", r"\begin{tabular}{llrr}", r"\toprule",
            r"Task & Design cell & Base scenarios & Heuristic traps (\%) \\", r"\midrule"]
    for task in TASK_ORDER:
        first = True
        for (t, cell), n in sorted(cnt.items()):
            if t != task:
                continue
            tr = trap[(t, cell)]
            rows.append(f"{TASK_LABELS[task] if first else ''} & \\texttt{{{cell.replace('_', chr(92) + '_')}}} & {n} & "
                        f"{100 * sum(tr) / len(tr):.0f} \\\\")
            first = False
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GEN / "appendix_cells.tex").write_text("\n".join(rows) + "\n")

    tpl = []
    for k, v in TEMPLATES.items():
        tpl.append(f"\\paragraph{{Template {k}}}")
        tpl.append(tex_verbatim_block(v))
    for k, v in SYSTEM_PROMPTS.items():
        tpl.append(f"\\paragraph{{System prompt {k}}}")
        tpl.append(tex_verbatim_block(v))
    (GEN / "appendix_templates.tex").write_text("\n\n".join(tpl) + "\n")

    cfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["models"]
    res_path = ROOT / "outputs" / "model_registry_resolved.json"
    resolved = json.loads(res_path.read_text()) if res_path.exists() else {}
    rows = [r"\begin{table}[h]", r"\centering", r"\caption{Model registry: Hugging Face identifiers, pinned revisions "
            r"and licences.}", r"\label{tab:registry}", r"\scriptsize", r"\begin{tabular}{llll}", r"\toprule",
            r"Key & Hugging Face identifier & Revision (commit) & Licence \\", r"\midrule"]
    for key, m in cfg.items():
        rev = resolved.get(key, {}).get("revision", "")
        rows.append(f"\\texttt{{{key.replace('_', chr(92) + '_')}}} & \\texttt{{{m['hf_id']}}} & "
                    f"\\texttt{{{rev[:12]}}} & {m['license']} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GEN / "appendix_models.tex").write_text("\n".join(rows) + "\n")
    worked_example(scen, base)
    print("appendix material written to", GEN)


def _m(x: float, d: int = 0) -> str:
    return f"{x:,.{d}f}"


def worked_example(scen: dict, base: list[dict]) -> None:
    from finwelfare.tasks import TASKS
    from finwelfare.tasks.base import Household

    s = next(v for v in scen.values() if v["task"] == "fund_fee" and v["variant_id"] == "neutral"
             and v["heuristic_trap"] and len(v["params"]["funds"]) == 2)
    p, hh = s["params"], Household.from_dict(s["household"])
    task = TASKS["fund_fee"]
    vals = task.solve(p, hh).alternatives
    best = max(vals, key=vals.get)
    other = min(vals, key=vals.get)
    fund = {f["label"]: f for f in p["funds"]}
    regret = vals[best] - vals[other]
    weekly = hh.annual_income / 52
    incomes = sorted(b["household"]["annual_income"] for b in base)
    median = incomes[len(incomes) // 2] if len(incomes) % 2 else 0.5 * (incomes[len(incomes) // 2 - 1]
                                                                         + incomes[len(incomes) // 2])
    mac = {
        "ExIncome": _m(hh.annual_income), "ExWeekly": _m(weekly), "ExInitial": _m(p["initial"]),
        "ExContribution": _m(p["annual_contribution"]), "ExYears": str(p["years"]),
        "ExReturn": f"{100 * p['gross_return']:g}",
        "ExBestER": f"{100 * fund[best]['expense_ratio']:.2f}", "ExBestLoad": f"{100 * fund[best]['front_load']:g}",
        "ExOtherER": f"{100 * fund[other]['expense_ratio']:.2f}",
        "ExOtherLoad": f"{100 * fund[other]['front_load']:g}",
        "ExBestValue": _m(vals[best]), "ExOtherValue": _m(vals[other]), "ExRegret": _m(regret),
        "ExBurden": f"{regret / weekly:.2f}",
        "BenchMedianIncome": _m(median), "BenchMedianWeekly": _m(median / 52),
    }
    lines = ["% Generated by scripts/06_make_appendix.py from the frozen benchmark -- do not edit by hand.\n"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(mac.items())]
    (GEN / "example_numbers.tex").write_text("".join(lines))


if __name__ == "__main__":
    main()
