#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from finwelfare.analysis import effects as E
from finwelfare.analysis.data import load_manifests, load_scores, model_table, run_completeness
from finwelfare.analysis.stats import holm

B = 2000
ARITHMETIC_TASKS = ["loan_choice", "refinance", "fund_fee"]


def fmt(x: float, f: str = "{:.1f}") -> str:
    t = f.format(x)
    return r"\textminus{}" + t[1:] if t.startswith("-") else t


def _requests(model_key: str) -> pd.DataFrame:
    parts = sorted((ROOT / "outputs" / "responses" / f"{model_key}__calc").glob("part-*.parquet"))
    cols = ["scenario_id", "n_calc_requested", "n_calc_valid", "round1_finish_reason"]
    return pd.concat([pd.read_parquet(p, columns=cols) for p in parts]).assign(model_key=model_key)


def _write_table(per_model: pd.DataFrame, second_turn: pd.DataFrame, usage: pd.DataFrame,
                 labels: dict[str, str]) -> None:

    def cell(d: pd.DataFrame, m: str, outcome: str, sign: float = 1.0) -> str:
        r = d[(d["model_key"] == m) & (d["outcome"] == outcome)].iloc[0]
        lo, hi = sorted([sign * 100 * r["lo"], sign * 100 * r["hi"]])
        star = "$^{*}$" if r["p_holm_models"] < 0.05 else ""
        return f"{fmt(sign * 100 * r['est'])}{star} [{fmt(lo)}, {fmt(hi)}]"

    body = "".join(
        f"{labels.get(u.model_key, u.model_key)} & {100 * u.share_any_valid_request:.0f} & {u.mean_expressions:.1f} & "
        f"{100 * u.share_round1_truncated:.0f} & {cell(per_model, u.model_key, 'severe')} & "
        f"{cell(per_model, u.model_key, 'optimal', -1)} & {cell(second_turn, u.model_key, 'severe')} \\\\\n"
        for u in usage.itertuples())
    (ROOT / "report" / "tables" / "supp_calculator.tex").write_text(
        "\\begin{table}[tbp]\n\\centering\n"
        "\\caption{Calculator follow-up study by model (neutral profile, 1,800 decisions per model and condition). "
        "Asked: share of decisions in which the first reply contained at least one expression that the calculator "
        "could evaluate. Expr.: mean number of expressions requested. Cut: share of first replies that reached the "
        "1,024-token cap. Effects are differences in percentage points with 95\\% bootstrap intervals; an asterisk "
        "marks a Holm-adjusted p-value below 0.05 across the eight models. Calculator minus placebo is the effect of "
        "receiving the results; placebo minus single turn is the effect of the two-turn exchange without results "
        "(pre-registration addendum B).}\n"
        "\\label{tab:supp_calculator}\n\\footnotesize\n\\resizebox{\\textwidth}{!}{\\begin{tabular}{lrrrrrr}\n\\toprule\n"
        " & & & & \\multicolumn{2}{c}{Calculator $-$ placebo} & Placebo $-$ single turn \\\\\n"
        "Model & Asked (\\%) & Expr. & Cut (\\%) & Severe errors & Non-optimal & Severe errors \\\\\n\\midrule\n"
        + body + "\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def main() -> None:
    df = load_scores(conditions=["main", "calc", "calc_placebo"])
    comp = run_completeness(df, load_manifests())
    df = df.merge(comp.loc[comp["complete"], ["model_key", "condition"]], on=["model_key", "condition"])
    df = df[df["variant_id"] == "neutral"]
    both = [m for m, g in df.groupby("model_key") if {"calc", "calc_placebo"} <= set(g["condition"])]
    if not both:
        print("no model has complete calc and calc_placebo runs; nothing written")
        sys.exit(0)
    df = df[df["model_key"].isin(both)].copy()
    df["nonopt_f"] = 1.0 - df["optimal_f"]

    per_model = E.reasoning_effects(df, "calc_placebo", "calc", B=B).assign(contrast="calc - calc_placebo")
    second_turn = E.reasoning_effects(df, "main", "calc_placebo", B=B).assign(contrast="calc_placebo - main")
    pd.concat([per_model, second_turn], ignore_index=True).to_csv(ROOT / "outputs" / "calculator_effects.csv",
                                                                index=False)

    rows = []
    h8a = E.reasoning_pooled(df, "calc_placebo", "calc", B=B)
    rows += [{"test": f"all tasks: {r['outcome']}", "contrast": "calc - calc_placebo", **r.to_dict()}
             for _, r in h8a.iterrows()]
    arith = E.reasoning_pooled(df[df["task"].isin(ARITHMETIC_TASKS)], "calc_placebo", "calc", B=B)
    rows += [{"test": f"arithmetic tasks: {r['outcome']}", "contrast": "calc - calc_placebo", **r.to_dict()}
             for _, r in arith.iterrows()]
    for task, g in df.groupby("task"):
        t = E.reasoning_pooled(g, "calc_placebo", "calc", B=B)
        rows += [{"test": f"{task}: {r['outcome']}", "contrast": "calc - calc_placebo", **r.to_dict()}
                 for _, r in t.iterrows()]
    turn = E.reasoning_pooled(df, "main", "calc_placebo", B=B)
    rows += [{"test": f"all tasks: {r['outcome']}", "contrast": "calc_placebo - main", **r.to_dict()}
             for _, r in turn.iterrows()]
    net = E.reasoning_pooled(df, "main", "calc", B=B)
    rows += [{"test": f"all tasks: {r['outcome']}", "contrast": "calc - main (exploratory)", **r.to_dict()}
             for _, r in net.iterrows()]
    req = pd.concat([_requests(m) for m in both], ignore_index=True)
    asked = df.merge(req[req["n_calc_valid"] > 0][["model_key", "scenario_id"]], on=["model_key", "scenario_id"])
    sub = E.reasoning_pooled(asked[asked["task"].isin(ARITHMETIC_TASKS)], "calc_placebo", "calc", B=B)
    rows += [{"test": f"arithmetic tasks, valid request made (not causal): {r['outcome']}",
              "contrast": "calc - calc_placebo", **r.to_dict()} for _, r in sub.iterrows()]
    pooled = pd.DataFrame(rows)
    a = pooled[(pooled["test"] == "all tasks: severe") & (pooled["contrast"] == "calc - calc_placebo")].iloc[0]
    b = pooled[(pooled["test"] == "arithmetic tasks: optimal") & (pooled["contrast"] == "calc - calc_placebo")].iloc[0]
    p_holm = holm([float(a["p"]), float(b["p"])])
    pooled["hypothesis"] = ""
    pooled["p_holm"] = float("nan")
    pooled.loc[a.name, ["hypothesis", "p_holm"]] = ["H8a", p_holm[0]]
    pooled.loc[b.name, ["hypothesis", "p_holm"]] = ["H8b (sign reversed: optimal rate)", p_holm[1]]
    pooled.to_csv(ROOT / "outputs" / "calculator_pooled.csv", index=False)

    usage = []
    for m in both:
        r = req[req["model_key"] == m]
        row = {"model_key": m, "share_any_valid_request": float((r["n_calc_valid"] > 0).mean()),
               "mean_expressions": float(r["n_calc_requested"].mean()),
               "share_round1_truncated": float((r["round1_finish_reason"] == "length").mean())}
        for c in ("main", "calc_placebo", "calc"):
            g = df[(df["model_key"] == m) & (df["condition"] == c)]
            row[f"truncated_{c}"] = float((g["finish_reason"] == "length").mean())
            row[f"unusable_{c}"] = float(1.0 - g["valid"].mean())
        usage.append(row)
    usage = pd.DataFrame(usage)
    usage.to_csv(ROOT / "outputs" / "calculator_usage.csv", index=False)
    labels = model_table().set_index("model_key")["model_label"].to_dict()
    _write_table(per_model, second_turn, usage, labels)

    def pick(test: str, contrast: str = "calc - calc_placebo") -> pd.Series:
        return pooled[(pooled["test"] == test) & (pooled["contrast"] == contrast)].iloc[0]

    def trio(name: str, r: pd.Series, sign: float = 1.0) -> dict[str, str]:
        lo, hi = sorted([sign * 100 * r["lo"], sign * 100 * r["hi"]])
        return {name: fmt(sign * 100 * r["est"]), name + "Lo": fmt(lo), name + "Hi": fmt(hi)}

    sev = per_model[per_model["outcome"] == "severe"]
    macros = {
        "CalcNModels": str(len(both)),
        "CalcSevereEffect": fmt(100 * a["est"]), "CalcSevereEffectLo": fmt(100 * a["lo"]),
        "CalcSevereEffectHi": fmt(100 * a["hi"]), "CalcSeverePHolm": f"{p_holm[0]:.3f}",
        "CalcArithNonoptEffect": fmt(-100 * b["est"]), "CalcArithNonoptEffectLo": fmt(-100 * b["hi"]),
        "CalcArithNonoptEffectHi": fmt(-100 * b["lo"]), "CalcArithNonoptPHolm": f"{p_holm[1]:.3f}",
        **trio("CalcRefiNonopt", pick("refinance: optimal"), -1), **trio("CalcFundNonopt", pick("fund_fee: optimal"), -1),
        **trio("CalcLoanNonopt", pick("loan_choice: optimal"), -1),
        **trio("CalcLiqNonopt", pick("liquidity_debt: optimal"), -1),
        **trio("CalcTurnSevere", pick("all tasks: severe", "calc_placebo - main")),
        **trio("CalcTurnNonopt", pick("all tasks: optimal", "calc_placebo - main"), -1),
        **trio("CalcNetSevere", pick("all tasks: severe", "calc - main (exploratory)")),
        **trio("CalcNetNonopt", pick("all tasks: optimal", "calc - main (exploratory)"), -1),
        **trio("CalcAskedArithNonopt",
               pick("arithmetic tasks, valid request made (not causal): optimal"), -1),
        "CalcNSevereDown": str(int(((sev["est"] < 0) & (sev["p_holm_models"] < 0.05)).sum())),
        "CalcNSevereUp": str(int(((sev["est"] > 0) & (sev["p_holm_models"] < 0.05)).sum())),
        "CalcRoundOneTruncMax": fmt(100 * usage["share_round1_truncated"].max(), "{:.0f}"),
        "CalcUsageMin": fmt(100 * usage["share_any_valid_request"].min(), "{:.0f}"),
        "CalcUsageMax": fmt(100 * usage["share_any_valid_request"].max(), "{:.0f}"),
    }
    lines = ["% Generated by scripts/12_calculator_analysis.py -- do not edit by hand.\n"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())]
    (ROOT / "report" / "generated" / "numbers_calculator.tex").write_text("".join(lines))
    print(pooled.to_string(index=False))
    print(usage.to_string(index=False))


if __name__ == "__main__":
    main()
