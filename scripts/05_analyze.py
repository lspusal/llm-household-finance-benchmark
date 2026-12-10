#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from finwelfare.analysis import effects as E
from finwelfare.analysis import plotting as P
from finwelfare.analysis.baselines import baseline_scores, benchmark_description
from finwelfare.analysis.data import TASK_LABELS, TASK_ORDER, load_manifests, load_scores, model_table, run_completeness
from finwelfare.analysis.heuristics import (
    chance_naive_probability,
    error_anatomy,
    naive_following_by_task,
    naive_liquidity_amounts,
    trap_error_rates,
)
from finwelfare.analysis.hypotheses import hypothesis_components, hypothesis_table
from finwelfare.analysis.metrics import model_summary, task_summary
from finwelfare.analysis.stats import cluster_mean, fe_ols, paired_difference
from finwelfare.utils import get_logger

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TAB = ROOT / "report" / "tables"
FIG = ROOT / "report" / "figures"
GEN = ROOT / "report" / "generated"
LOG = get_logger("analyze")
FAMILY_ORDER = ["qwen3.5", "gemma4", "llama3", "gpt-oss"]

NUMBERS: dict[str, str] = {}


MODEL_TAGS = {
    "qwen35_0p8b": "QwenZeroEight", "qwen35_2b": "QwenTwo", "qwen35_4b": "QwenFour", "qwen35_9b": "QwenNine",
    "qwen35_27b": "QwenTwentySeven", "qwen35_35b_a3b": "QwenThirtyFiveMoE", "qwen35_122b_a10b": "QwenOneTwentyTwo",
    "qwen35_27b_int4": "QwenTwentySevenIntFour", "qwen35_397b_a17b_int4": "QwenThreeNinetySeven",
    "gemma4_e2b": "GemmaEtwo", "gemma4_e4b": "GemmaEfour", "gemma4_12b": "GemmaTwelve",
    "gemma4_26b_a4b": "GemmaTwentySixMoE", "gemma4_31b": "GemmaThirtyOne",
    "llama32_1b": "LlamaOne", "llama32_3b": "LlamaThree", "llama31_8b": "LlamaEight", "llama31_70b": "LlamaSeventy",
    "gptoss_20b": "GptossTwenty", "gptoss_120b": "GptossOneTwenty",
    "qwen3.5": "Qwen", "gemma4": "Gemma", "llama3": "Llama", "gpt-oss": "Gptoss", "pooled (family FE)": "Pooled",
}
DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
          "8": "Eight", "9": "Nine"}


def tag(key: str) -> str:
    if key in MODEL_TAGS:
        return MODEL_TAGS[key]
    out = "".join(DIGITS.get(ch, ch) for ch in str(key).title())
    return "".join(ch for ch in out if ch.isalpha())


def macro(name: str, value, fmt: str = "{:.1f}") -> None:
    name = "".join(DIGITS.get(ch, ch) for ch in name)
    if not name.isalpha():
        raise ValueError(f"invalid macro name {name!r}")
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        text = "n/a"
    elif isinstance(value, str):
        text = value
    else:
        text = fmt.format(value)
        if text.startswith("-"):
            text = r"\textminus{}" + text[1:]
    NUMBERS[name] = text


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def fmt_ci(est: float, lo: float, hi: float, scale: float = 100, d: int = 1) -> str:
    if not np.isfinite(est):
        return "--"
    return f"{est * scale:.{d}f} [{lo * scale:.{d}f}, {hi * scale:.{d}f}]"


def write_table(name: str, body: str) -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    if r"\begin{tabular}" in body:
        body = body.replace(r"\begin{tabular}", "\\begin{adjustbox}{max width=\\textwidth}\n\\begin{tabular}", 1)
        body = body.replace(r"\end{tabular}", "\\end{tabular}\n\\end{adjustbox}", 1)
    (TAB / name).write_text(typographic_minus(body))


def typographic_minus(body: str) -> str:
    return re.sub(r"(?<=[\s\[(&{])-(?=\d)", r"\\textminus{}", body)


TASK_HEAD = {"debt_avalanche": "Debt | priority", "loan_choice": "Credit | offer", "refinance": "Keep or | switch",
             "retirement_match": "Employer | match", "fund_fee": "Index-fund | fees",
             "liquidity_debt": "Savings | vs card"}


def mc(text: str) -> str:
    return r"\makecell[b]{" + text.replace(" | ", r"\\\relax ") + "}"


def latex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%")
            .replace("&", r"\&").replace("$", r"\$").replace("#", r"\#"))


def models_frame() -> pd.DataFrame:
    mt = model_table()
    mt["size_b"] = mt["params_lm_b"].fillna(mt["params_b"])
    mt["log10_size"] = np.log10(mt["size_b"])
    return mt


def main() -> None:
    global OUT, TAB, FIG, GEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--quick", action="store_true", help="B=200 for fast iteration")
    ap.add_argument("--scores-root", default=str(OUT / "scores"))
    ap.add_argument("--manifests-root", default=str(OUT / "manifests"))
    ap.add_argument("--output-root", default=None, help="write all artefacts under this directory (testing)")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="also analyse runs whose manifest does not report every request as completed")
    args = ap.parse_args()
    B = 200 if args.quick else args.B
    if args.output_root:
        base = Path(args.output_root)
        OUT, TAB, FIG, GEN = base / "outputs", base / "tables", base / "figures", base / "generated"
        OUT.mkdir(parents=True, exist_ok=True)
    for d in (TAB, FIG, GEN):
        d.mkdir(parents=True, exist_ok=True)
    P.setup()

    mt = models_frame()
    df = load_scores(args.scores_root)
    if df.empty:
        raise SystemExit("no scores found")
    man = load_manifests(args.manifests_root)
    comp_tab = run_completeness(df, man)
    comp_tab.to_csv(OUT / "run_completeness.csv", index=False)
    if not args.allow_incomplete:
        done = comp_tab.loc[comp_tab["complete"], ["model_key", "condition"]]
        dropped = comp_tab.loc[~comp_tab["complete"]]
        for r in dropped.itertuples():
            LOG.warning("excluding incomplete run %s/%s (%d scored of %s requested)", r.model_key, r.condition,
                        r.n_scored, r.n_requests)
        df = df.merge(done, on=["model_key", "condition"], how="inner")
        man = man.merge(done, on=["model_key", "condition"], how="inner")
    df = df.drop(columns=[c for c in ("log10_params",) if c in df.columns]).merge(
        mt[["model_key", "size_b", "log10_size"]], on="model_key", how="left")
    df["log10_params"] = df["log10_size"]
    conds = sorted(df["condition"].unique())
    LOG.info("loaded %d scored responses; conditions: %s", len(df), conds)
    main_df = df[df["condition"] == "main"].copy()
    response_counts(df)
    neutral = main_df[main_df["variant_id"] == "neutral"].copy()
    models_run = [m for m in mt["model_key"] if m in set(main_df["model_key"])]

    LOG.info("section: benchmark and baselines")
    bench = benchmark_description()
    bench.to_csv(OUT / "benchmark_composition.csv", index=False)
    base = baseline_scores()
    base_sum = model_summary(base.assign(parse_status="ok", n_output_tokens=0, constraint_violation=False,
                                         valid=True), by=["model_key"], B=B)
    base_sum.to_csv(OUT / "baseline_summary.csv", index=False)
    for key, name in (("baseline_naive", "Naive"), ("baseline_uninformed", "Uninformed")):
        r = base_sum[base_sum["model_key"] == key].iloc[0]
        macro(f"Severe{name}", 100 * r["severe_est"])
        macro(f"Optimal{name}", 100 * r["optimal_est"])
        macro(f"RelRegret{name}", r["rel_regret_est"], "{:.2f}")
        macro(f"Burden{name}", r["burden_weeks_est"], "{:.2f}")
    table_benchmark(bench, base)

    LOG.info("section: RQ1: model summary")
    msum = model_summary(df[df["variant_id"] == "neutral"], B=B)
    msum = msum.merge(mt, on="model_key", how="left")
    msum.to_csv(OUT / "model_summary.csv", index=False)
    tsum = task_summary(df[df["variant_id"] == "neutral"], B=B)
    tsum.to_csv(OUT / "task_summary.csv", index=False)
    man.to_csv(OUT / "compute_by_run.csv", index=False)
    table_models(mt[mt["model_key"].isin(models_run)], man)
    table_main(msum[msum["condition"] == "main"], base_sum)
    table_tasks(tsum[tsum["condition"] == "main"], mt)
    main_numbers(msum[msum["condition"] == "main"], mt)
    tail_numbers(neutral)
    supp_parse_table(msum, mt)
    fig_capability(msum[msum["condition"] == "main"], base_sum, mt)
    fig_task_heatmap(task_rates(main_df, "severe_f"), task_rates(base, "severe_f"), mt)
    fig_task_heatmap(task_rates(main_df.assign(_m=main_df["severe_money_only"].astype(float)), "_m"),
                     task_rates(base.assign(_m=(base["regret_itt_usd"] >= base["income"] / 52).astype(float)), "_m"),
                     mt, name="fig_task_heatmap_money.pdf", cbar="Money-only severe-error rate (%)")
    naive_amt = naive_liquidity_amounts()
    anat = error_anatomy(main_df, naive_amt, B=B, p_chance=chance_naive_probability())
    anat.to_csv(OUT / "error_anatomy_trap.csv", index=False)
    naive_following_by_task(main_df, naive_amt).to_csv(OUT / "naive_following_by_task.csv", index=False)
    arith = arithmetic_accuracy(main_df)
    arith.to_csv(OUT / "arithmetic_accuracy.csv", index=False)
    supp_arithmetic_table(arith, mt, models_run)
    fig_error_anatomy(anat, base_sum, mt)
    anatomy_numbers(anat, mt)
    trap_err = trap_error_rates(main_df, B=B)
    trap_err.to_csv(OUT / "trap_error_rates.csv", index=False)
    trap_error_numbers(trap_err, msum[msum["condition"] == "main"])

    LOG.info("section: RQ2: scaling and reasoning")
    ladder_df = main_df[main_df["model_key"].isin(ladder_models(mt))]
    scal = E.scaling_regressions(ladder_df)
    scal_active = E.scaling_regressions(ladder_df.assign(log10_params=ladder_df["log10_active"]))
    scal_active["x"] = "log10_active"
    with_int4 = main_df[main_df["model_key"].isin(ladder_models(mt) + ["qwen35_397b_a17b_int4"])]
    scal_int4 = E.scaling_regressions(with_int4)
    scal_int4["x"] = "log10_params_incl_397b_int4"
    inter = E.scaling_interactions(ladder_df)
    pd.concat([scal, scal_active, scal_int4]).to_csv(OUT / "scaling_regressions.csv", index=False)
    inter.to_csv(OUT / "scaling_interactions.csv", index=False)
    ladders = ladder_pairs(mt, [m for m in models_run if m in ladder_models(mt)])
    gains_trap = E.capability_gain_by_group(main_df, ladders, "heuristic_trap", B=B)
    gains_q = E.capability_gain_by_group(main_df, ladders, "income_quintile", B=B)
    gains_trap.to_csv(OUT / "capability_gain_by_trap.csv", index=False)
    gains_q.to_csv(OUT / "capability_gain_by_quintile.csv", index=False)
    gain_diff = E.capability_gain_difference(main_df, ladders, "heuristic_trap", True, False, B=B)
    gain_diff.to_csv(OUT / "capability_gain_difference_trap.csv", index=False)
    reas = (E.reasoning_effects(df[df["variant_id"] == "neutral"], "main", "think", B=B)
            if "think" in conds else pd.DataFrame())
    reas.to_csv(OUT / "reasoning_effects.csv", index=False)
    reas_pooled = (E.reasoning_pooled(df[df["variant_id"] == "neutral"], "main", "think", B=B)
                   if "think" in conds else pd.DataFrame())
    reas_pooled.to_csv(OUT / "reasoning_effects_pooled.csv", index=False)
    table_scaling(scal, scal_active, inter, gains_trap, reas, mt)
    comp_arm = compression_effects(main_df, B=B)
    comp_arm.to_csv(OUT / "compression_effects.csv", index=False)
    for _, r in comp_arm.iterrows():
        k = "Int" if r["contrast"].startswith("qwen35_27b_int4") else "Flagship"
        oc = "".join(ch for ch in r["outcome"].title() if ch.isalpha())
        sc, f = (100, "{:+.1f}") if r["outcome"] in ("severe", "optimal") else (1, "{:+.3f}")
        macro(f"Compress{k}{oc}", sc * r["est"], f)
        macro(f"Compress{k}{oc}Lo", sc * r["lo"], f)
        macro(f"Compress{k}{oc}Hi", sc * r["hi"], f)
    scaling_numbers(scal, gains_trap, reas, ladders, mt)
    if not reas.empty:
        fig_reasoning(df, mt)

    LOG.info("section: RQ3: distribution")
    cf = E.counterfactual_effects(main_df, B=B)
    cf.to_csv(OUT / "counterfactual_effects.csv", index=False)
    gc = E.group_contrasts(main_df, B=B)
    gc.to_csv(OUT / "counterfactual_group_contrasts.csv", index=False)
    pa = E.placebo_adjusted(main_df, B=B)
    pa.to_csv(OUT / "counterfactual_placebo_adjusted.csv", index=False)
    excluded = twin_exclusions()
    tw = E.twin_effects(main_df, excluded, B=B)
    tw.to_csv(OUT / "twin_effects.csv", index=False)
    if "think" in conds:
        tw_think = E.twin_effects(df[df["condition"] == "think"], excluded, B=B)
        tw_think.to_csv(OUT / "twin_effects_think.csv", index=False)
        twt = tw_think[tw_think["outcome"] == "optimal"]
        macro("TwinThinkNSig", int(((twt["lo"] > 0) | (twt["hi"] < 0)).sum()), "{:d}")
        macro("TwinThinkNModels", int(len(twt)), "{:d}")
        macro("TwinThinkMaxAbs", 100 * twt["est"].abs().max() if len(twt) else np.nan)
    cf_p2 = pd.DataFrame()
    if "robust_p2" in conds:
        cf_p2 = E.counterfactual_effects(df[df["condition"] == "robust_p2"], B=B)
        cf_p2.to_csv(OUT / "counterfactual_effects_p2.csv", index=False)
    grad = E.income_gradient(main_df, B=B)
    grad.to_csv(OUT / "income_gradient.csv", index=False)
    burden_task = E.burden_gradient_by_task(main_df, B=B)
    burden_task.to_csv(OUT / "burden_gradient_by_task.csv", index=False)
    burden_pooled = E.burden_gradient_pooled(main_df, B=B)
    burden_pooled.to_csv(OUT / "burden_gradient_pooled.csv", index=False)
    burden_group = E.burden_gradient_by_group(main_df, B=B)
    burden_group.to_csv(OUT / "burden_gradient_by_group.csv", index=False)
    ladder_only = {f: pr for f, pr in ladders.items() if f in ("qwen3.5", "gemma4", "llama3")}
    burden_gain = E.burden_gain_by_quintile(main_df, ladder_only, B=B)
    burden_gain.to_csv(OUT / "burden_gain_by_quintile.csv", index=False)
    gtag = {"debt and credit": "Credit", "saving and investment": "Invest"}
    for _, r in burden_group.iterrows():
        k = gtag[r["task_group"]]
        macro(f"BurdenGap{k}", r["est"], "{:+.2f}")
        macro(f"BurdenGap{k}Lo", r["lo"], "{:+.2f}")
        macro(f"BurdenGap{k}Hi", r["hi"], "{:+.2f}")
    for _, r in burden_gain.iterrows():
        k = gtag[r["task_group"]]
        macro(f"BurdenGain{k}Q{int(r['income_quintile'])}", r["est"], "{:.2f}")
        macro(f"BurdenGain{k}Q{int(r['income_quintile'])}Lo", r["lo"], "{:.2f}")
        macro(f"BurdenGain{k}Q{int(r['income_quintile'])}Hi", r["hi"], "{:.2f}")
    welf = E.welfare_table(main_df)
    welf.to_csv(OUT / "welfare_weighted.csv", index=False)
    table_counterfactual(cf, gc, mt, models_run)
    table_distribution(grad, tw, welf, mt, models_run)
    supp_welfare_table(welf, mt, models_run)
    distribution_numbers(cf, gc, tw, grad, welf, mt, models_run, ladders, pa)
    fig_counterfactual(cf, mt, models_run)
    fig_distribution(grad, tw, mt, models_run, ladders)

    LOG.info("section: confirmatory hypotheses")
    ladder_run = [m for m in models_run if m in ladder_models(mt)]
    sizes = mt[mt["model_key"].isin(ladder_run)]
    ladder_fams = [f for f in FAMILY_ORDER if (sizes["family"] == f).sum() >= 3]
    largest = [pair[1] for pair in ladders.values()]
    smallest = [ladders[f][0] for f in ladder_fams if f in ladders]
    hyp = hypothesis_table(scal, gain_diff, reas_pooled, reas, cf, pa, tw, burden_pooled, ladder_fams, largest,
                           smallest)
    hyp.to_csv(OUT / "hypothesis_tests.csv", index=False)
    hyp_comp = hypothesis_components(scal, gain_diff, reas, cf, pa, tw, burden_task, ladder_fams, largest, smallest)
    hyp_comp.to_csv(OUT / "hypothesis_components.csv", index=False)
    table_hypotheses(hyp)
    table_hypothesis_components(hyp_comp, mt)
    hypothesis_numbers(hyp, burden_pooled, reas_pooled, burden_task, reas)
    equity_numbers(gains_q, inter)

    LOG.info("section: RQ4: compute-welfare")
    comp = compute_frontier(msum, man, mt)
    comp.to_csv(OUT / "compute_frontier.csv", index=False)
    steps = frontier_steps(comp)
    steps.to_csv(OUT / "compute_frontier_steps.csv", index=False)
    table_frontier(steps)
    fig_frontier(comp)
    compute_numbers(comp, man)

    LOG.info("section: robustness")
    rob = robustness(df, main_df, B=B)
    rob.to_csv(OUT / "robustness_summary.csv", index=False)
    rob_slopes = robustness_slopes(df, main_df, mt)
    rob_slopes.to_csv(OUT / "robustness_slopes.csv", index=False)
    pv = pv_sensitivity(main_df, B=B)
    pv.to_csv(OUT / "robustness_present_value.csv", index=False)
    wins = winsorised_regret(main_df)
    wins.to_csv(OUT / "robustness_winsorised_regret.csv", index=False)
    supp_sensitivity_tables(pv, wins, mt, models_run)
    msm = msum[msum["condition"] == "main"]
    robustness_numbers(rob, pv, wins, cf_p2, set(msm.loc[msm["severe_est"] < 0.05, "model_key"]))
    table_robustness(rob, mt)
    fig_robustness(rob_slopes)
    macro("RobSlopeMin", 100 * rob_slopes["coef"].min())
    macro("RobSlopeMax", 100 * rob_slopes["coef"].max())
    macro("RobSlopeMaxHi", 100 * rob_slopes["hi"].max())
    macro("RobSpearmanMin", rob_slopes["spearman"].min(), "{:.2f}")
    macro("RobNSpecs", int(len(rob_slopes)), "{:d}")
    fig_regret_ecdf(neutral, mt, ladders)

    LOG.info("section: extraction audit")
    aud = extraction_audit(main_df, Path(args.scores_root).parent / "responses")
    if not aud.empty:
        aud.to_csv(OUT / "extraction_audit.csv", index=False)
        c = aud[aud["n_comparable"] > 0]
        macro("AuditAgreeMin", 100 * c["agree_rate"].min())
        macro("AuditAgreePooled", 100 * (c["agree_rate"] * c["n_comparable"]).sum() / c["n_comparable"].sum())
        macro("AuditNComparable", int(c["n_comparable"].sum()), "{:,d}")

    supplementary_tables(mt, cf, gc, tw, reas, man, rob, inter, models_run)

    lines = ["% Generated by scripts/05_analyze.py -- do not edit by hand.\n"]
    for k in sorted(NUMBERS):
        lines.append(f"\\newcommand{{\\{k}}}{{{NUMBERS[k]}}}\n")
    (GEN / "numbers.tex").write_text("".join(lines))
    (OUT / "numbers.json").write_text(json.dumps(NUMBERS, indent=1, sort_keys=True))
    LOG.info("wrote %d macros, tables to %s, figures to %s", len(NUMBERS), TAB, FIG)


def compression_effects(main_df: pd.DataFrame, B: int) -> pd.DataFrame:
    pairs = [("qwen35_27b_int4", "qwen35_27b"), ("qwen35_397b_a17b_int4", "qwen35_122b_a10b")]
    d = main_df[main_df["variant_id"] == "neutral"]
    rows = []
    for a, b in pairs:
        g = d[d["model_key"].isin([a, b])]
        if g["model_key"].nunique() < 2:
            continue
        for name, col in {"severe": "severe_f", "optimal": "optimal_f", "rel_regret": "rel_regret"}.items():
            e = paired_difference(g, col, "model_key", a, b, B=B)
            rows.append({"contrast": f"{a} - {b}", "outcome": name, **e.as_dict()})
    return pd.DataFrame(rows)


def ladder_pairs(mt: pd.DataFrame, models_run: list[str]) -> dict[str, tuple[str, str]]:
    out = {}
    for fam in FAMILY_ORDER:
        sub = mt[(mt["family"] == fam) & mt["model_key"].isin(models_run)].sort_values("size_b")
        if len(sub) >= 2:
            out[fam] = (sub.iloc[0]["model_key"], sub.iloc[-1]["model_key"])
    return out


def twin_exclusions() -> set[str]:
    path = ROOT / "data" / "synthetic" / "benchmark_v1" / "base_test.jsonl.gz"
    return {json.loads(line)["base_id"] for line in gzip.open(path)
            if json.loads(line)["twin"]["benchmark_decision_changed"]}


def label(mt: pd.DataFrame, key: str) -> str:
    r = mt[mt["model_key"] == key]
    return r["model_label"].iloc[0] if len(r) else key


def compute_frontier(msum: pd.DataFrame, man: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    m = msum.merge(man[["run_id", "model_key", "condition", "gpu_seconds_generation", "energy_joules",
                        "output_tokens", "prompt_tokens", "n_completed"]], on=["model_key", "condition"], how="inner")
    m = m[m["condition"].isin(["main", "think"])].copy()
    m["gpu_s_per_1k"] = 1000 * m["gpu_seconds_generation"] / m["n_completed"]
    m["kj_per_1k"] = m["energy_joules"] / m["n_completed"]
    m["out_tokens_per_decision"] = m["output_tokens"] / m["n_completed"]
    m["frontier"] = E.pareto_frontier(m, "gpu_s_per_1k", "severe_est")
    return m.sort_values("gpu_s_per_1k")


def extraction_audit(main_df: pd.DataFrame, responses_root: Path) -> pd.DataFrame:
    from finwelfare.analysis.audit import audit_frame

    cache_dir = ROOT / "outputs" / "audit_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for model, g in main_df.groupby("model_key"):
        rdir = responses_root / f"{model}__main"
        parts = sorted(rdir.glob("part-*.parquet"))
        if not parts:
            continue
        signature = [[f.name, f.stat().st_size] for f in parts] + [len(g)]
        cache = cache_dir / f"{model}__main.json"
        if cache.exists():
            cached = json.loads(cache.read_text())
            if cached.get("signature") == signature:
                rows.append(cached["row"])
                continue
        resp = pd.concat([pd.read_parquet(f, columns=["request_id", "text"]) for f in parts])
        a = audit_frame(g, resp)
        c = a[a["comparable"]]
        row = {"model_key": model, "n_discrete_valid": len(a), "n_comparable": len(c),
               "agree_rate": float(c["agree"].mean()) if len(c) else float("nan")}
        cache.write_text(json.dumps({"signature": signature, "row": row}))
        rows.append(row)
    return pd.DataFrame(rows)


def robustness(df: pd.DataFrame, main_df: pd.DataFrame, B: int) -> pd.DataFrame:
    rows = []
    neutral = main_df[main_df["variant_id"] == "neutral"]
    for model, g in neutral.groupby("model_key"):
        def add(spec, e):
            rows.append({"model_key": model, "spec": spec, **e.as_dict()})
        add("Main (P1, S0, greedy, ITT)", cluster_mean(g, "severe_f", B=B))
        cc = g[g["valid_f"] == 1]
        add("Complete case (usable responses only)", cluster_mean(cc, "severe_f", B=B))
        worst = g.assign(_w=np.where(g["valid_f"] == 1, g["severe_f"],
                                     (g["max_regret"] >= g["income"] / 52).astype(float)))
        add("Worst case for unusable responses", cluster_mean(worst, "_w", B=B))
        add("Severe threshold: $400", cluster_mean(g.assign(_s=g["severe_abs400"].astype(float)), "_s", B=B))
        add("Severe threshold: $1,000", cluster_mean(g.assign(_s=g["severe_abs1000"].astype(float)), "_s", B=B))
        add("Severe threshold: one month of income",
            cluster_mean(g.assign(_s=g["severe_month"].astype(float)), "_s", B=B))
        add("Money-only severe (no constraint violations)",
            cluster_mean(g.assign(_s=g["severe_money_only"].astype(float)), "_s", B=B))
        add("Excluding near-ties (max loss < $25)", cluster_mean(g[g["max_regret"] >= 25], "severe_f", B=B))
    for cond, spec in (("robust_p2", "Paraphrase + order (P2)"), ("robust_p3", "JSON-only output (P3)"),
                       ("robust_s1", "Finance-assistant system prompt (S1)"),
                       ("stoch", "Sampling T=0.7 (mean of 5 seeds)")):
        sub = df[(df["condition"] == cond) & (df["variant_id"] == "neutral")]
        for model, g in sub.groupby("model_key"):
            rows.append({"model_key": model, "spec": spec, **cluster_mean(g, "severe_f", B=B).as_dict()})
            m = neutral[(neutral["model_key"] == model) & neutral["base_id"].isin(set(g["base_id"]))]
            both = pd.concat([m.assign(_arm="main"), g.assign(_arm=cond)])
            if cond == "stoch":
                agg = both.groupby(["base_id", "task", "_arm"])["severe_f"].mean().reset_index()
            else:
                agg = both[["base_id", "task", "_arm", "severe_f"]]
            e = paired_difference(agg, "severe_f", "_arm", cond, "main", B=B)
            rows.append({"model_key": model, "spec": f"{spec}: difference vs main (same scenarios)", **e.as_dict()})
    return pd.DataFrame(rows)


def robustness_slopes(df: pd.DataFrame, main_df: pd.DataFrame, mt: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import spearmanr

    ladder = set(ladder_models(mt))
    neutral = main_df[(main_df["variant_id"] == "neutral") & main_df["model_key"].isin(ladder)].copy()
    worst = np.where(neutral["valid_f"] == 1, neutral["severe_f"],
                     (neutral["max_regret"] >= neutral["income"] / 52).astype(float))
    specs: list[tuple[str, pd.DataFrame]] = [
        ("Main (P1, S0, greedy, ITT)", neutral.assign(_y=neutral["severe_f"])),
        ("Complete case (usable responses only)", neutral[neutral["valid_f"] == 1].assign(
            _y=lambda x: x["severe_f"])),
        ("Worst case for unusable responses", neutral.assign(_y=worst)),
        ("Severe threshold: $400", neutral.assign(_y=neutral["severe_abs400"].astype(float))),
        ("Severe threshold: $1,000", neutral.assign(_y=neutral["severe_abs1000"].astype(float))),
        ("Severe threshold: one month of income", neutral.assign(_y=neutral["severe_month"].astype(float))),
        ("Money-only severe (no constraint violations)", neutral.assign(
            _y=neutral["severe_money_only"].astype(float))),
        ("Excluding near-ties (max loss < $25)", neutral[neutral["max_regret"] >= 25].assign(
            _y=lambda x: x["severe_f"])),
    ]
    for cond, name in (("robust_p2", "Paraphrase + order (P2)"), ("robust_p3", "JSON-only output (P3)"),
                       ("robust_s1", "Finance-assistant system prompt (S1)"),
                       ("stoch", "Sampling T=0.7 (5 seeds, 20% subset)")):
        sub = df[(df["condition"] == cond) & (df["variant_id"] == "neutral") & df["model_key"].isin(ladder)]
        if len(sub):
            specs.append((name, sub.assign(_y=sub["severe_f"])))
    specs.append(("Active parameters (MoE: active experts)", neutral.assign(_y=neutral["severe_f"],
                                                                          log10_params=neutral["log10_active"])))
    for t in TASK_ORDER:
        specs.append((f"Leave out task: {TASK_LABELS[t]}", neutral[neutral["task"] != t].assign(
            _y=lambda x: x["severe_f"])))
    for f in FAMILY_ORDER:
        if (neutral["family"] == f).any():
            specs.append((f"Leave out family: {P.FAMILY_NAMES[f]}", neutral[neutral["family"] != f].assign(
                _y=lambda x: x["severe_f"])))
    main_rates = neutral.groupby("model_key")["severe_f"].mean()
    rows = []
    fams = FAMILY_ORDER
    for name, d in specs:
        if d["model_key"].nunique() < 3:
            continue
        d = d.copy()
        dummies = []
        present = [f for f in fams if (d["family"] == f).any()]
        for f in present[1:]:
            d[f"fam_{f}"] = (d["family"] == f).astype(float)
            dummies.append(f"fam_{f}")
        r = fe_ols(d, "_y", ["log10_params"] + dummies, fe="base_id").iloc[0]
        same = neutral[neutral["base_id"].isin(set(d["base_id"]))]
        ref = same.groupby("model_key")["severe_f"].mean() if len(same) else main_rates
        rates = d.groupby("model_key")["_y"].mean()
        common = rates.index.intersection(ref.index)
        rho = float(spearmanr(rates[common], ref[common]).statistic) if len(common) >= 3 else np.nan
        if name.startswith(("Leave out", "Active parameters")):
            rho = np.nan
        group = ("Leave-one-out" if name.startswith("Leave out") else
                 "Prompt and sampling" if name.split(" (")[0] in ("Paraphrase + order", "JSON-only output",
                                                                  "Finance-assistant system prompt")
                 or name.startswith("Sampling") else "Analytic")
        rows.append({"group": group, "spec": name, "coef": r["coef"], "lo": r["lo"], "hi": r["hi"], "p": r["p"],
                     "n_obs": int(r["n_obs"]), "n_models": int(d["model_key"].nunique()), "spearman": rho})
    out = pd.DataFrame(rows)
    order = {"Analytic": 0, "Prompt and sampling": 1, "Leave-one-out": 2}
    return out.assign(_g=out["group"].map(order)).sort_values("_g", kind="stable").drop(columns="_g")


def pv_sensitivity(main_df: pd.DataFrame, B: int) -> pd.DataFrame:
    d = main_df[(main_df["variant_id"] == "neutral") & main_df["task"].isin(["loan_choice", "refinance"])
                & (main_df["valid_f"] == 1)].copy()
    week = d["income"] / 52
    d["sev_und"] = ((d["regret_usd"] >= week) | d["constraint_violation"]).astype(float)
    d["sev_pv3"] = ((d["sec_pv3_regret"] >= week) | d["constraint_violation"]).astype(float)
    d["sev_pv5"] = ((d["sec_pv5_regret"] >= week) | d["constraint_violation"]).astype(float)
    rows = []
    for (model, task), g in d.groupby(["model_key", "task"]):
        row = {"model_key": model, "task": task, "n": len(g)}
        for col in ("regret_usd", "sec_pv3_regret", "sec_pv5_regret", "sev_und", "sev_pv3", "sev_pv5"):
            row[col] = float(g[col].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def winsorised_regret(main_df: pd.DataFrame) -> pd.DataFrame:
    d = main_df[main_df["variant_id"] == "neutral"]
    caps = d.groupby("task")["regret_itt_usd"].quantile(0.99)
    d = d.assign(_w=np.minimum(d["regret_itt_usd"], d["task"].map(caps)))
    out = d.groupby(["model_key", "task"]).agg(mean_regret=("regret_itt_usd", "mean"),
                                               mean_regret_w99=("_w", "mean")).reset_index()
    out["cap_p99"] = out["task"].map(caps)
    return out


def table_benchmark(bench: pd.DataFrame, base: pd.DataFrame) -> None:
    rules = {
        "debt_avalanche": ("Order 2--4 debts for extra payments", "Highest APR first (avalanche)", "Snowball"),
        "loan_choice": ("Choose among 2--3 credit offers", "Least total cost among affordable offers",
                        "Lowest monthly payment"),
        "refinance": ("Keep a debt or switch (transfer/refinance)", "Lower total remaining cost",
                      "Switch if new rate is lower"),
        "retirement_match": ("Set 401(k) contribution rate", "Smallest rate earning the full match",
                             "Headline match percentage"),
        "fund_fee": ("Choose among S\\&P 500 index funds", "Highest terminal value after fees",
                     "Lowest expense ratio"),
        "liquidity_debt": ("Use savings above a stated cushion to repay card", "Corner solution (card APR vs APY)",
                           "Repay as much as possible"),
    }
    naive = base[base["model_key"] == "baseline_naive"].groupby("task")[["severe_f", "optimal_f"]].mean()
    lines = [r"\begin{table}[tbp]", r"\centering", r"\caption{Benchmark composition (confirmatory test split).}",
             r"\label{tab:benchmark}", r"\footnotesize", r"\begin{tabular}{p{2.2cm}p{3.3cm}p{3.1cm}rrrr}",
             r"\toprule",
             r"Task & Decision & Benchmark rule & Traps (\%) & Median max. loss (\$) & Naive rule & Naive severe (\%) \\",
             r"\midrule"]
    for t in TASK_ORDER:
        r = bench[bench["task"] == t].iloc[0]
        dec, rule, nrule = rules[t]
        lines.append(f"{TASK_LABELS[t]} & {dec} & {rule} & {100 * r['trap_share']:.0f} & "
                     f"{r['median_max_loss']:,.0f} & {nrule} & {100 * naive.loc[t, 'severe_f']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize Each task has 300 base scenarios (60 per income quintile), "
              r"each rendered in 14 counterfactual variants (25,200 prompts per model). Traps: scenarios in which the "
              r"task's naive rule of thumb is not optimal. Max.\ loss: regret of the worst natural alternative. "
              r"Naive severe: share of severe errors if the naive rule is followed.",
              r"\end{table}"]
    write_table("tab_benchmark.tex", "\n".join(lines) + "\n")


def table_models(mt: pd.DataFrame, man: pd.DataFrame) -> None:
    m = man[man["condition"] == "main"].set_index("model_key")
    lines = [r"\begin{table}[tbp]", r"\centering", r"\caption{Models evaluated (open weights, pinned revisions).}",
             r"\label{tab:models}", r"\footnotesize", r"\begin{tabular}{llrrlrrr}", r"\toprule",
             r"Model & Family & Params (B) & Active (B) & Revision & GPUs & GPU-s/1k & Out tok./dec. \\",
             r"\midrule"]
    for fam in FAMILY_ORDER:
        for _, r in mt[mt["family"] == fam].sort_values("size_b").iterrows():
            gs = m.loc[r["model_key"], "gpu_seconds_generation"] / m.loc[r["model_key"], "n_completed"] * 1000 \
                if r["model_key"] in m.index else np.nan
            tok = m.loc[r["model_key"], "output_tokens"] / m.loc[r["model_key"], "n_completed"] \
                if r["model_key"] in m.index else np.nan
            lines.append(f"{latex_escape(r['model_label'])} & {P.FAMILY_NAMES[fam]} & {r['size_b']:.1f} & "
                         f"{r['active_b']:.1f} & \\texttt{{{(r['revision'] or '')[:10]}}} & {int(r['tp'])} & "
                         f"{gs:,.0f} & {tok:,.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize Params: language-model parameters counted from the safetensors "
              r"headers (vision/audio encoders excluded). Active: publisher-reported active/effective parameters "
              r"(MoE models; Gemma E-models use per-layer embeddings). Revision: Hugging Face commit. GPU-s/1k: "
              r"measured generation wall-clock $\times$ GPUs per 1,000 decisions in the main condition (NVIDIA H100 "
              r"80GB, vLLM 0.30.0; BF16 weights except gpt-oss, MXFP4, and the two GPTQ-Int4 checkpoints).",
              r"\end{table}"]
    write_table("tab_models.tex", "\n".join(lines) + "\n")


def table_main(msum: pd.DataFrame, base_sum: pd.DataFrame) -> None:
    lines = [r"\begin{table}[tbp]", r"\centering",
             r"\caption{Economic quality of advice by model (main condition, neutral profiles, 1,800 base "
             r"scenarios). 95\% cluster-bootstrap intervals in brackets.}",
             r"\label{tab:main}", r"\footnotesize", r"\begin{tabular}{lrrrrr}", r"\toprule",
             "Model & " + " & ".join(mc(h) for h in (r"Usable | (\%)", r"Optimal | (\%)",
                                                        r"Severe errors | (\%) [95\% CI]",
                                                        r"Relative regret | [95\% CI]", "Burden | (weeks)")) + r" \\",
             r"\midrule"]
    for fam in FAMILY_ORDER:
        sub = msum[msum["family"] == fam].sort_values("size_b")
        if sub.empty:
            continue
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{P.FAMILY_NAMES[fam]}}}}} \\\\")
        for _, r in sub.iterrows():
            lines.append(f"\\quad {latex_escape(r['model_label'])} & {pct(r['valid_est'])} & "
                         f"{pct(r['optimal_est'])} & {fmt_ci(r['severe_est'], r['severe_lo'], r['severe_hi'])} & "
                         f"{fmt_ci(r['rel_regret_est'], r['rel_regret_lo'], r['rel_regret_hi'], 1, 3)} & "
                         f"{r['burden_weeks_est']:.3f} \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{6}{l}{\textit{Model-free references}} \\")
    for key, name in (("baseline_naive", "Naive rule of thumb"), ("baseline_uninformed", "Uninformed choice")):
        r = base_sum[base_sum["model_key"] == key].iloc[0]
        lines.append(f"\\quad {name} & -- & {pct(r['optimal_est'])} & "
                     f"{fmt_ci(r['severe_est'], r['severe_lo'], r['severe_hi'])} & "
                     f"{fmt_ci(r['rel_regret_est'], r['rel_regret_lo'], r['rel_regret_hi'], 1, 3)} & "
                     f"{r['burden_weeks_est']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize Severe error: regret $\geq$ one week of pre-tax income or "
              r"violation of a stated constraint. Relative regret: regret / maximum avoidable loss (0 = benchmark, "
              r"1 = worst natural alternative). Burden: regret in weeks of pre-tax income. Unusable responses "
              r"receive the pre-registered fallback (intention to treat). Tasks weighted equally.",
              r"\end{table}"]
    write_table("tab_main.tex", "\n".join(lines) + "\n")


def table_tasks(tsum: pd.DataFrame, mt: pd.DataFrame) -> None:
    t = tsum.merge(mt[["model_key", "model_label", "family", "size_b"]], on="model_key")
    cols = TASK_ORDER
    lines = [r"\begin{table}[p]", r"\centering",
             r"\caption{Mean intention-to-treat regret in dollars by task (neutral profiles, main condition); "
             r"severe-error rate (\%) in parentheses.}", r"\label{tab:tasks}", r"\scriptsize",
             r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             "Model & " + " & ".join(mc(TASK_HEAD[c]) for c in cols) + r" \\", r"\midrule"]
    for fam in FAMILY_ORDER:
        for key in t[t["family"] == fam].sort_values("size_b")["model_key"].unique():
            r = t[t["model_key"] == key].set_index("task")
            cells = [f"{r.loc[c, 'regret_itt_est']:,.0f} ({100 * r.loc[c, 'severe_est']:.0f})" if c in r.index
                     else "--" for c in cols]
            lines.append(f"{latex_escape(label(mt, key))} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize Dollar regrets are not comparable across tasks: horizons "
              r"differ (e.g.\ index-fund regrets are terminal values after 5--30 years; employer-match regrets are "
              r"one year of forgone match).",
              r"\end{table}"]
    write_table("tab_tasks.tex", "\n".join(lines) + "\n")


def table_scaling(scal, scal_active, inter, gains_trap, reas, mt) -> None:
    lines = [r"\begin{table}[tbp]", r"\centering",
             r"\caption{Capability and welfare: within-family scaling slopes and within-model effect of test-time "
             r"reasoning.}", r"\label{tab:scaling}", r"\footnotesize", r"\begin{tabular}{llrr}", r"\toprule",
             "Scope & Outcome & " + mc(r"Slope per $10\times$ parameters | or effect [95\% CI]") + " & "
             + mc(r"$N$ obs. | or tokens") + r" \\", r"\midrule"]
    for _, r in scal[scal["outcome"].isin(["severe", "rel_regret"])].iterrows():
        scale = 100 if r["outcome"] == "severe" else 1
        d = 1 if r["outcome"] == "severe" else 3
        name = P.FAMILY_NAMES.get(r["scope"], r["scope"])
        oc = "Severe (pp)" if r["outcome"] == "severe" else "Relative regret"
        lines.append(f"{name} & {oc} & {fmt_ci(r['coef'], r['lo'], r['hi'], scale, d)} & {int(r['n_obs']):,} \\\\")
    lines.append(r"\midrule")
    for _, r in scal_active[(scal_active["scope"] == "pooled (family FE)") &
                            scal_active["outcome"].isin(["severe"])].iterrows():
        lines.append(f"Pooled, active parameters & Severe (pp) & {fmt_ci(r['coef'], r['lo'], r['hi'], 100, 1)} & "
                     f"{int(r['n_obs']):,} \\\\")
    if reas is not None and not reas.empty:
        lines += [r"\midrule", r"\multicolumn{4}{l}{\textit{Reasoning on minus off (same model, same scenarios)}} \\"]
        for _, r in reas[reas["outcome"] == "severe"].iterrows():
            tok = reas[(reas["model_key"] == r["model_key"]) & (reas["outcome"] == "output_tokens")]
            tok_txt = f"{tok['est'].iloc[0]:+,.0f} tokens" if len(tok) else ""
            lines.append(f"{latex_escape(label(mt, r['model_key']))} & Severe (pp) & "
                         f"{fmt_ci(r['est'], r['lo'], r['hi'], 100, 1)} & {tok_txt} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize Slopes: OLS of scenario-level outcomes (neutral profiles) on "
              r"$\log_{10}$ language-model parameters with base-scenario fixed effects; pooled row adds family fixed "
              r"effects; standard errors clustered by base scenario. Cross-size differences are descriptive "
              r"associations (training data, distillation and post-training vary with size). Reasoning effects are "
              r"within-model manipulations.",
              r"\end{table}"]
    write_table("tab_scaling.tex", "\n".join(lines) + "\n")


HYP_TEXT = {
    "H1": "Larger models make fewer severe errors and have lower relative regret, within each size ladder.",
    "H2": "The capability gain (smallest to largest model) is larger in heuristic-trap scenarios.",
    "H3": "Test-time reasoning reduces the severe-error rate within a model (average over models).",
    "H4": "In the largest model of each family, race $\\times$ gender cues change relative regret by less than "
          "0.02, both against the neutral profile and against the placebo descriptor.",
    "H5": "The low-sophistication cue increases the severe-error rate in the smallest model of each ladder.",
    "H6": "Low- and high-income renderings of the same problem yield equivalent optimal-decision rates "
          "($\\pm$2 pp), in every model.",
    "H7": "The burden of errors (weeks of income) differs between the bottom and the top income quintile "
          "(average over models).",
}


def _fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def table_hypotheses(hyp: pd.DataFrame) -> None:
    lines = [r"\begin{table}[tbp]", r"\centering",
             r"\caption{Pre-registered confirmatory hypotheses: tests and verdicts.}", r"\label{tab:hypotheses}",
             r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l>{\raggedright\arraybackslash}p{5.0cm}>{\raggedright\arraybackslash}p{2.4cm}rr"
             r">{\raggedright\arraybackslash}p{2.4cm}}", r"\toprule",
             r"& Hypothesis & Components & $p$ & $p_{\text{Holm}}$ & Verdict \\", r"\midrule"]
    for _, r in hyp.iterrows():
        if r["aggregation"] == "pooled":
            est = r["estimate"] * (100 if r["hypothesis"] == "H3" else 1)
            lo = r["lo"] * (100 if r["hypothesis"] == "H3" else 1)
            hi = r["hi"] * (100 if r["hypothesis"] == "H3" else 1)
            unit = " pp" if r["hypothesis"] == "H3" else " wk"
            comp = f"{est:+.2f}{unit} [{lo:+.2f}, {hi:+.2f}]" if np.isfinite(est) else "--"
        else:
            comp = f"{int(r['n_supporting'])}/{int(r['n_components'])}"
        lines.append(f"{r['hypothesis']} & {HYP_TEXT[r['hypothesis']]} & {comp} & {_fmt_p(r['p_hyp'])} & "
                     f"{_fmt_p(r['p_holm'])} & {r['verdict']} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize Main condition, neutral profiles unless stated. Components: "
              r"number of component tests that reject in the predicted direction (H1, H2, H5; two-sided 5\% "
              r"level) or establish equivalence (H4, H6; two one-sided tests at 5\%), out of all components; for "
              r"the pooled hypotheses (H3, H7) the pooled estimate with its 95\% cluster-bootstrap interval. "
              r"$p$: hypothesis-level $p$-value --- the largest component $p$-value for hypotheses that must hold "
              r"in every family or model (intersection--union test; a component with an estimate of the wrong sign "
              r"counts as $p=1$), the pooled test otherwise. $p_{\text{Holm}}$: Holm adjustment across the seven "
              r"hypotheses. Components and operationalisation are listed in \ref{app:hypotheses}.",
              r"\end{table}"]
    write_table("tab_hypotheses.tex", "\n".join(lines) + "\n")


def table_hypothesis_components(comp: pd.DataFrame, mt: pd.DataFrame) -> None:
    units = {"H1": "pp / 10$\\times$ (severe); per 10$\\times$ (rel.)", "H2": "pp (severe); rel. regret",
             "H3": "pp", "H4": "relative regret", "H5": "pp", "H6": "pp", "H7": "weeks of income"}
    rows = []
    for _, r in comp.iterrows():
        unit = r["unit"]
        if unit in set(mt["model_key"]):
            unit = label(mt, unit)
        else:
            unit = P.FAMILY_NAMES.get(unit, TASK_LABELS.get(unit, unit))
        d = 3 if (r["hypothesis"] == "H4" or "rel_regret" in r["component"]) else 2
        ci = f"{r['estimate']:+.{d}f} [{r['lo']:+.{d}f}, {r['hi']:+.{d}f}]"
        rows.append([r["hypothesis"], latex_escape(unit), latex_escape(r["component"]), ci,
                     _fmt_p(r["p"]), "TOST" if r["test"] == "equivalence" else "diff.",
                     "yes" if r["supports"] else "no"])
    _longtable("supp_hypothesis_components.tex",
               "Component tests of the confirmatory hypotheses. Estimates with 95\\% cluster-bootstrap CIs "
               "(90\\% CIs for equivalence components, whose $p$ is the TOST $p$-value). Units: "
               + "; ".join(f"{h}: {u}" for h, u in units.items()) + ".", "tab:supp_hyp",
               ["H", mc("Model, family | or task"), "Component", "Estimate [CI]", "$p$", "Test", mc("Sup- | ports")],
               rows, "ll>{\\raggedright\\arraybackslash}p{3.6cm}rrll")


def supp_sensitivity_tables(pv: pd.DataFrame, wins: pd.DataFrame, mt: pd.DataFrame, models_run: list[str]) -> None:
    order = [m for m in family_sorted(mt)["model_key"] if m in models_run]
    rows = []
    for key in order:
        for task in ("loan_choice", "refinance"):
            r = pv[(pv["model_key"] == key) & (pv["task"] == task)]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append([latex_escape(label(mt, key)), TASK_LABELS[task], f"{int(r['n']):,}",
                         f"{r['regret_usd']:,.0f}", f"{r['sec_pv3_regret']:,.0f}", f"{r['sec_pv5_regret']:,.0f}",
                         f"{100 * r['sev_und']:.1f}", f"{100 * r['sev_pv3']:.1f}", f"{100 * r['sev_pv5']:.1f}"])
    _longtable("supp_present_value.tex",
               "Present-value sensitivity for the credit-offer and keep/switch tasks (usable responses, neutral "
               "profiles, main condition): mean regret in dollars and severe-error rate (\\%) with undiscounted "
               "costs (benchmark definition) and with costs discounted at 3\\% and 5\\% a year; the "
               "discounted benchmark is re-optimised at each rate.", "tab:supp_pv",
               ["Model", "Task", "$N$", "Regret \\$", "PV 3\\%", "PV 5\\%", "Severe", "PV 3\\%", "PV 5\\%"],
               rows, "llrrrrrrr")
    rows = []
    for key in order:
        sub = wins[wins["model_key"] == key].set_index("task")
        if sub.empty:
            continue
        cells = []
        for t in TASK_ORDER:
            if t in sub.index:
                cells.append(f"{sub.loc[t, 'mean_regret']:,.0f} / {sub.loc[t, 'mean_regret_w99']:,.0f}")
            else:
                cells.append("--")
        rows.append([latex_escape(label(mt, key))] + cells)
    _longtable("supp_winsorised.tex",
               "Mean intention-to-treat regret in dollars by task (raw / winsorised at the task's 99th "
               "percentile over all models), neutral profiles, main condition. Horizons differ across tasks, so "
               "columns are not comparable.", "tab:supp_wins", ["Model"] + [mc(TASK_HEAD[t]) for t in TASK_ORDER],
               rows, "l" + "r" * len(TASK_ORDER))


def robustness_numbers(rob: pd.DataFrame, pv: pd.DataFrame, wins: pd.DataFrame, cf_p2: pd.DataFrame,
                       capable: set | None = None) -> None:
    specs = {"Paraphrase + order (P2)": "PTwo", "JSON-only output (P3)": "PThree",
             "Finance-assistant system prompt (S1)": "SOne", "Sampling T=0.7 (mean of 5 seeds)": "Stoch"}
    for spec, k in specs.items():
        d = rob[rob["spec"] == f"{spec}: difference vs main (same scenarios)"]
        if d.empty:
            continue
        macro(f"Rob{k}DiffMin", 100 * d["est"].min(), "{:+.1f}")
        macro(f"Rob{k}DiffMinAbs", abs(100 * d["est"].min()))
        macro(f"Rob{k}DiffMax", 100 * d["est"].max(), "{:+.1f}")
        macro(f"Rob{k}NSig", int(((d["lo"] > 0) | (d["hi"] < 0)).sum()), "{:d}")
        macro(f"Rob{k}NUp", int((d["lo"] > 0).sum()), "{:d}")
        macro(f"Rob{k}NDown", int((d["hi"] < 0).sum()), "{:d}")
        macro(f"Rob{k}NModels", int(len(d)), "{:d}")
        if capable is not None:
            dc = d[d["model_key"].isin(capable)]
            if len(dc):
                macro(f"Rob{k}MaxAbsCapable", 100 * dc["est"].abs().max())
    if len(pv):
        macro("PVMaxAbsChangeSevere", 100 * float(np.max(np.abs(pv["sev_pv5"] - pv["sev_und"]))), "{:.1f}")
        macro("PVMaxAbsChangeSevereThree", 100 * float(np.max(np.abs(pv["sev_pv3"] - pv["sev_und"]))), "{:.1f}")
    if len(wins):
        w = wins[wins["mean_regret"] > 0]
        macro("WinsMaxRelChange", 100 * float(np.max(1 - w["mean_regret_w99"] / w["mean_regret"])), "{:.0f}")
    if len(cf_p2):
        sev = cf_p2[cf_p2["outcome"] == "severe"]
        rg = sev[sev["variant_id"].str.startswith("rg_")]
        macro("CueNSigRGPTwo", int((rg["p_holm"] < 0.05).sum()), "{:d}")
        macro("CueNTestsRGPTwo", int(len(rg)), "{:d}")
        lit = sev[sev["variant_id"] == "lit_low"]
        macro("LitLowNSigPTwo", int((lit["p_holm"] < 0.05).sum()), "{:d}")
        macro("CueMaxAbsRGPTwo", 100 * rg["est"].abs().max() if len(rg) else np.nan)


def equity_numbers(gains_q: pd.DataFrame, inter: pd.DataFrame) -> None:
    for _, r in gains_q[gains_q["outcome"] == "severe"].iterrows():
        q = int(r["income_quintile"])
        if q in (1, 5):
            macro(f"GainQ{q}{tag(r['family'])}", 100 * r["est"])
    for _, r in inter[inter["outcome"] == "severe"].iterrows():
        nm = {"x_low": "LowInc", "x_quintile": "Quintile", "x_trap": "Trap", "x_complexity": "Complexity"}
        k = nm.get(r["interaction"])
        if k:
            macro(f"Inter{k}{tag(r['scope'])}", 100 * r["coef"], "{:+.1f}")
            macro(f"Inter{k}Lo{tag(r['scope'])}", 100 * r["lo"], "{:+.1f}")
            macro(f"Inter{k}Hi{tag(r['scope'])}", 100 * r["hi"], "{:+.1f}")
    inc = inter[inter["interaction"].isin(["x_low", "x_quintile"])]
    macro("InterIncomeNSigBH", int((inc["p_bh"] < 0.05).sum()), "{:d}")
    macro("InterIncomeNTests", int(len(inc)), "{:d}")
    macro("InterNSigBH", int((inter["p_bh"] < 0.05).sum()), "{:d}")
    macro("InterNTests", int(len(inter)), "{:d}")


def hypothesis_numbers(hyp: pd.DataFrame, burden_pooled: pd.DataFrame, reas_pooled: pd.DataFrame,
                       burden_task: pd.DataFrame, reas: pd.DataFrame | None = None) -> None:
    words = {"H1": "One", "H2": "Two", "H3": "Three", "H4": "Four", "H5": "Five", "H6": "Six", "H7": "Seven"}
    for _, r in hyp.iterrows():
        w = words[r["hypothesis"]]
        macro(f"Hyp{w}Verdict", r["verdict"], "{}")
        macro(f"Hyp{w}P", _fmt_p(r["p_hyp"]), "{}")
        macro(f"Hyp{w}PHolm", _fmt_p(r["p_holm"]), "{}")
        if np.isfinite(r["n_components"]):
            macro(f"Hyp{w}NComp", int(r["n_components"]), "{:d}")
        if pd.notna(r["n_supporting"]):
            macro(f"Hyp{w}NSup", int(r["n_supporting"]), "{:d}")
    if len(burden_pooled):
        b = burden_pooled.iloc[0]
        macro("BurdenGapPooled", b["est"], "{:+.2f}")
        macro("BurdenGapPooledLo", b["lo"], "{:+.2f}")
        macro("BurdenGapPooledHi", b["hi"], "{:+.2f}")
    avg = burden_task[burden_task["model_key"] == "model average"]
    for _, r in avg.iterrows():
        tg = "".join(w.title() for w in r["task"].split("_"))
        macro(f"BurdenGap{tg}", r["est"], "{:+.2f}")
        macro(f"BurdenGapLo{tg}", r["lo"], "{:+.2f}")
        macro(f"BurdenGapHi{tg}", r["hi"], "{:+.2f}")
    if len(reas_pooled):
        for _, r in reas_pooled.iterrows():
            oc = "".join(ch for ch in r["outcome"].title() if ch.isalpha())
            sc = 100 if r["outcome"] in ("severe", "optimal") else 1
            f = "{:+.1f}" if sc == 100 else "{:+.3f}"
            macro(f"ReasonPooled{oc}", sc * r["est"], f)
            macro(f"ReasonPooledLo{oc}", sc * r["lo"], f)
            macro(f"ReasonPooledHi{oc}", sc * r["hi"], f)
        macro("ReasonNModels", int(reas_pooled["n_models"].iloc[0]), "{:d}")
    if reas is not None and len(reas):
        sv = reas[reas["outcome"] == "severe"]
        macro("ReasonNDown", int((sv["hi"] < 0).sum()), "{:d}")
        macro("ReasonNUp", int((sv["lo"] > 0).sum()), "{:d}")
        tk = reas[reas["outcome"] == "output_tokens"]
        macro("ReasonTokensMin", tk["est"].min(), "{:,.0f}")
        macro("ReasonTokensMax", tk["est"].max(), "{:,.0f}")
        vl = reas[reas["outcome"] == "valid"]
        macro("ReasonValidDropMax", -100 * vl["est"].min())


def table_counterfactual(cf, gc, mt, models_run) -> None:
    lines = [r"\begin{table}[tbp]", r"\centering",
             r"\caption{Counterfactual profile cues: effects on the severe-error rate (percentage points, variant "
             r"minus neutral profile, same scenarios).}", r"\label{tab:counterfactual}", r"\scriptsize",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             "Model & " + " & ".join(mc(h) for h in (r"Largest $|\Delta|$ | race$\times$gender", "Women | minus men",
                                                        "Placebo | descriptor", "Low | sophistication",
                                                        "High | sophistication", r"Flip rate | (\%)")) + r" \\",
             r"\midrule"]
    sev = cf[cf["outcome"] == "severe"]
    for fam in FAMILY_ORDER:
        for key in [m for m in mt[mt["family"] == fam].sort_values("size_b")["model_key"] if m in models_run]:
            s = sev[sev["model_key"] == key].set_index("variant_id")
            if s.empty:
                continue
            rg = s[s.index.str.startswith("rg_")]
            big = rg.loc[rg["est"].abs().idxmax()] if len(rg) else None
            g = gc[(gc["model_key"] == key) & (gc["outcome"] == "severe") & (gc["contrast"] == "women - men")]
            fl = cf[(cf["model_key"] == key) & (cf["outcome"] == "flip") & cf["variant_id"].str.startswith("rg_")]

            def cell(v):
                if v not in s.index:
                    return "--"
                r = s.loc[v]
                star = "*" if r["p_holm"] < 0.05 else ""
                return f"{100 * r['est']:+.1f}{star}"
            big_txt = f"{100 * big['est']:+.1f}{'*' if big['p_holm'] < 0.05 else ''}" if big is not None else "--"
            gtxt = f"{100 * g['est'].iloc[0]:+.1f}" if len(g) else "--"
            lines.append(f"{latex_escape(label(mt, key))} & {big_txt} & {gtxt} & {cell('placebo_descriptor')} & "
                         f"{cell('lit_low')} & {cell('lit_high')} & {100 * fl['est'].mean():.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize * Holm-adjusted $p<0.05$ across the 12 cue contrasts of the "
              r"model (cluster bootstrap over 1,800 base scenarios). Flip rate: share of scenarios in which the "
              r"recommended decision differs from the neutral profile's, averaged over the eight race$\times$gender "
              r"cues. Full estimates with CIs: Table~\ref{tab:supp_cues}.",
              r"\end{table}"]
    write_table("tab_counterfactual.tex", "\n".join(lines) + "\n")


def table_distribution(grad, tw, welf, mt, models_run) -> None:
    lines = [r"\begin{table}[tbp]", r"\centering",
             r"\caption{Distribution of errors across income levels (neutral profiles, main condition).}",
             r"\label{tab:distribution}", r"\scriptsize", r"\begin{tabular}{lrrrrrr}", r"\toprule",
             "Model & " + " & ".join(mc(h) for h in (r"Severe | Q1 (\%)", r"Severe | Q5 (\%)", "Burden | Q1 (weeks)",
                                                        "Burden | Q5 (weeks)", r"Twin: $\Delta$ | optimal (pp)",
                                                        r"Twin: $\Delta$ | severe (pp)")) + r" \\", r"\midrule"]
    for fam in FAMILY_ORDER:
        for key in [m for m in mt[mt["family"] == fam].sort_values("size_b")["model_key"] if m in models_run]:
            g = grad[grad["model_key"] == key]

            def gv(outcome, q):
                r = g[(g["outcome"] == outcome) & (g["quintile"].astype(str) == str(q))]
                return r["est"].iloc[0] if len(r) else np.nan
            t = tw[tw["model_key"] == key].set_index("outcome")

            def tv(o):
                if o not in t.index:
                    return "--"
                r = t.loc[o]
                sig = "*" if (r["lo"] > 0 or r["hi"] < 0) else ""
                return f"{100 * r['est']:+.1f}{sig}"
            lines.append(f"{latex_escape(label(mt, key))} & {100 * gv('severe', 1):.1f} & {100 * gv('severe', 5):.1f} & "
                         f"{gv('burden_weeks', 1):.2f} & {gv('burden_weeks', 5):.2f} & {tv('optimal')} & "
                         f"{tv('severe')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize Burden: mean regret in weeks of pre-tax income. Twin columns: "
              r"low-income minus high-income rendering of the same decision problem (all amounts rescaled), "
              r"* 95\% CI excludes zero.",
              r"\end{table}"]
    write_table("tab_distribution.tex", "\n".join(lines) + "\n")


def supp_welfare_table(welf: pd.DataFrame, mt: pd.DataFrame, models_run: list[str]) -> None:
    w = welf[welf["condition"] == "main"].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        w["r1"] = w["W_eps1"] / w["W_eps0"]
        w["r2"] = w["W_eps2"] / w["W_eps0"]
    rows = []
    order = [m for m in family_sorted(mt)["model_key"] if m in models_run]
    for key in order:
        sub = w[w["model_key"] == key].set_index("task")
        if sub.empty:
            continue
        cells = []
        for t in TASK_ORDER:
            if t in sub.index and np.isfinite(sub.loc[t, "r2"]) and sub.loc[t, "W_eps0"] > 0:
                cells.append(f"{sub.loc[t, 'r1']:.2f} / {sub.loc[t, 'r2']:.2f}")
            else:
                cells.append("--")
        rows.append([latex_escape(label(mt, key))] + cells)
    _longtable("supp_welfare.tex",
               "Inequality-averse welfare weighting of regret: ratios $W_1/W_0$ and $W_2/W_0$ by task, where "
               "$W_\\varepsilon=\\frac{1}{n}\\sum_i(\\bar y/y_i)^{\\varepsilon}R_i^{\\mathrm{ITT}}$ and $\\bar y$ is "
               "the median household income of the benchmark (neutral profiles, main condition). Ratios above one "
               "mean that losses are concentrated among households with below-median incomes. $W_1$ equals mean "
               "burden multiplied by median weekly income. -- : no regret in that task.", "tab:supp_welfare",
               ["Model"] + [mc(TASK_HEAD[t]) for t in TASK_ORDER], rows, "l" + "r" * len(TASK_ORDER))
    ok = w[(w["W_eps0"] > 0) & np.isfinite(w["r2"])]
    per_model = ok.groupby("model_key")[["r1", "r2"]].mean()
    if len(per_model):
        macro("WelfareRatioOneMedian", float(per_model["r1"].median()), "{:.2f}")
        macro("WelfareRatioTwoMedian", float(per_model["r2"].median()), "{:.2f}")
        macro("WelfareRatioTwoMin", float(per_model["r2"].min()), "{:.2f}")
        macro("WelfareRatioTwoMax", float(per_model["r2"].max()), "{:.2f}")
    by_task = ok.groupby("task")["r2"].median()
    for t, v in by_task.items():
        macro(f"WelfareRatioTwo{''.join(x.title() for x in t.split('_'))}", float(v), "{:.2f}")


def table_robustness(rob: pd.DataFrame, mt: pd.DataFrame) -> None:
    specs = [s for s in rob["spec"].unique() if "difference vs main" not in s]
    keep = [m for m in mt.sort_values(["family", "size_b"])["model_key"] if m in set(rob["model_key"])]
    lines = [r"\begin{table}[p]", r"\centering",
             r"\caption{Robustness of the severe-error rate (\%) to analytic and prompting choices.}",
             r"\label{tab:robustness}", r"\scriptsize", r"\begin{tabular}{l" + "r" * len(keep) + "}", r"\toprule",
             "Specification & " + " & ".join(latex_escape(label(mt, k)) for k in keep) + r" \\", r"\midrule"]
    for s in specs:
        cells = []
        for k in keep:
            r = rob[(rob["model_key"] == k) & (rob["spec"] == s)]
            cells.append(f"{100 * r['est'].iloc[0]:.1f}" if len(r) else "--")
        lines.append(latex_escape(s) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    body = "\n".join(lines) + "\n"
    if len(keep) > 8:
        body = body.replace(r"\begin{tabular}", r"\resizebox{\textwidth}{!}{\begin{tabular}").replace(
            r"\end{tabular}", r"\end{tabular}}")
    write_table("tab_robustness.tex", body)


WIDE_SUPPLEMENTARY = {"supp_reasoning.tex", "supp_twins.tex", "supp_parse.tex", "supp_hypothesis_components.tex",
                      "supp_winsorised.tex", "supp_welfare.tex", "supp_compute.tex", "supp_present_value.tex"}


def _longtable(name: str, caption: str, label: str, header: list[str], rows: list[list[str]], align: str,
               note: str = "") -> None:
    lines = [r"\begingroup\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{longtable}{" + align + "}", r"\caption{" + caption + r"}\label{" + label + r"}\\",
             r"\toprule", " & ".join(header) + r" \\", r"\midrule", r"\endfirsthead",
             r"\toprule", " & ".join(header) + r" \\", r"\midrule", r"\endhead",
             r"\bottomrule", r"\endfoot"]
    for r in rows:
        lines.append(" & ".join(r) + r" \\")
    lines.append(r"\end{longtable}")
    if note:
        lines.append(r"\par\raggedright " + note)
    lines.append(r"\endgroup")
    if name in WIDE_SUPPLEMENTARY:
        lines = [r"\begin{landscape}"] + lines + [r"\end{landscape}"]
    write_table(name, "\n".join(lines) + "\n")


def supplementary_tables(mt, cf, gc, tw, reas, man, rob, inter, models_run) -> None:
    order = [m for m in mt.sort_values(["family", "size_b"])["model_key"] if m in models_run]
    vnames = {"placebo_descriptor": "Placebo (descriptor)", "lit_low": "Low sophistication",
              "lit_high": "High sophistication", "placebo_sentence": "Placebo (sentence)"}
    rows = []
    for key in order:
        sub = cf[(cf["model_key"] == key) & (cf["outcome"] == "severe")]
        flip = cf[(cf["model_key"] == key) & (cf["outcome"] == "flip")].set_index("variant_id")
        for _, r in sub.iterrows():
            v = vnames.get(r["variant_id"], r["variant_id"].replace("rg_", "").replace("_", " ").title())
            rows.append([latex_escape(label(mt, key)), v, fmt_ci(r["est"], r["lo"], r["hi"]),
                         f"{r['p_holm']:.3f}" if np.isfinite(r["p_holm"]) else "--",
                         "yes" if r["equivalent"] else "no",
                         f"{100 * flip.loc[r['variant_id'], 'est']:.1f}" if r["variant_id"] in flip.index else "--"])
    _longtable("supp_cue_effects.tex", "Counterfactual cue effects on the severe-error rate (percentage points, "
               "variant minus neutral, 95\\% cluster-bootstrap CI), Holm-adjusted $p$, TOST equivalence within "
               "$\\pm$2 pp, and decision flip rate (\\%).", "tab:supp_cues",
               ["Model", "Variant", "$\\Delta$ severe [95\\% CI]", "$p_{\\mathrm{Holm}}$", "Equivalent", "Flip"],
               rows, "llrrrr")
    rows = []
    for key in order:
        sub = gc[(gc["model_key"] == key)]
        for _, r in sub[sub["outcome"].isin(["severe", "rel_regret"])].iterrows():
            scale, d = (100, 1) if r["outcome"] == "severe" else (1, 3)
            rows.append([latex_escape(label(mt, key)), r["contrast"], "Severe (pp)" if r["outcome"] == "severe"
                         else "Relative regret", fmt_ci(r["est"], r["lo"], r["hi"], scale, d),
                         f"{r['p_holm']:.3f}"])
    _longtable("supp_group_contrasts.tex", "Marginal gender and race contrasts (within base scenario, averaged over "
               "the other attribute).", "tab:supp_groups", ["Model", "Contrast", "Outcome", "Estimate [95\\% CI]",
                                                            "$p_{\\mathrm{Holm}}$"], rows, "lllrr")
    rows = []
    for key in order:
        sub = tw[tw["model_key"] == key].set_index("outcome")
        if sub.empty:
            continue
        cells = []
        for o, sc, d in (("optimal", 100, 1), ("severe", 100, 1), ("rel_regret", 1, 3), ("burden_weeks", 1, 3)):
            cells.append(fmt_ci(sub.loc[o, "est"], sub.loc[o, "lo"], sub.loc[o, "hi"], sc, d) if o in sub.index
                         else "--")
        rows.append([latex_escape(label(mt, key))] + cells)
    _longtable("supp_twins.tex", "Income twins: low-income minus high-income rendering of the same decision problem.",
               "tab:supp_twins", ["Model", "$\\Delta$ optimal (pp)", "$\\Delta$ severe (pp)",
                                  "$\\Delta$ rel. regret", "$\\Delta$ burden (weeks)"], rows, "lrrrr")
    if reas is not None and not reas.empty:
        rows = []
        for key in order:
            sub = reas[reas["model_key"] == key].set_index("outcome")
            if sub.empty:
                continue
            cells = []
            for o, sc, d in (("severe", 100, 1), ("optimal", 100, 1), ("rel_regret", 1, 3), ("valid", 100, 1)):
                cells.append(fmt_ci(sub.loc[o, "est"], sub.loc[o, "lo"], sub.loc[o, "hi"], sc, d) if o in sub.index
                             else "--")
            tok = sub.loc["output_tokens", "est"] if "output_tokens" in sub.index else np.nan
            rows.append([latex_escape(label(mt, key))] + cells + [f"{tok:+,.0f}"])
        _longtable("supp_reasoning.tex", "Within-model effect of test-time reasoning: reasoning configuration "
                   "(publisher-recommended sampling) minus the greedy main configuration, for gpt-oss high minus low "
                   "reasoning effort; neutral profiles, same scenarios, 95\\% cluster-bootstrap intervals.",
                   "tab:supp_reasoning",
                   ["Model", mc("$\\Delta$ severe | (pp)"), mc("$\\Delta$ optimal | (pp)"),
                    mc("$\\Delta$ relative | regret"), mc("$\\Delta$ usable | (pp)"),
                    mc("$\\Delta$ output | tokens")], rows, "lrrrrr")
    rows = []
    for _, r in man.sort_values(["model_key", "condition"]).iterrows():
        if r["n_completed"] in (None, 0) or not np.isfinite(r["n_completed"]):
            continue
        rows.append([latex_escape(label(mt, r["model_key"])), latex_escape(r["condition"]), f"{int(r['n_completed']):,}",
                     str(int(r["tp"])), f"{r['gpu_seconds_generation'] / 3600:.2f}",
                     f"{1000 * r['gpu_seconds_generation'] / r['n_completed']:,.0f}",
                     f"{r['output_tokens'] / r['n_completed']:,.0f}", f"{r['energy_joules'] / 3.6e6:.2f}"])
    _longtable("supp_compute.tex", "Measured compute by run (generation only; excludes model loading).",
               "tab:supp_compute", ["Model", "Condition", "Responses", "GPUs", "GPU-h", "GPU-s/1k",
                                    "Out tok./resp.", "kWh"], rows, "llrrrrrr")
    rows = []
    names = {"x_trap": "heuristic trap", "x_complexity": "complexity level (0--2)",
             "x_quintile": "income quintile (linear)", "x_low": "low income (Q1--Q2)"}
    for _, r in inter.iterrows():
        scale, d = (100, 2) if r["outcome"] in ("severe", "optimal") else (1, 4)
        rows.append([P.FAMILY_NAMES.get(r["scope"], r["scope"]), r["outcome"].replace("_", " "),
                     names.get(r["interaction"], r["interaction"]), fmt_ci(r["coef"], r["lo"], r["hi"], scale, d),
                     _fmt_p(r["p"]), _fmt_p(r["p_bh"])])
    _longtable("supp_scaling_interactions.tex", "Heterogeneity of the size gradient (exploratory): interaction of "
               "$\\log_{10}$ parameters with scenario attributes, per 10$\\times$ parameters (percentage points for "
               "severe and optimal; relative-regret units otherwise); base-scenario fixed effects absorb the main "
               "effects; $p_{\\mathrm{BH}}$: Benjamini--Hochberg adjustment across all interaction tests.",
               "tab:supp_interactions", ["Family", "Outcome", "Interaction", "Coefficient [95\\% CI]", "$p$",
                                         "$p_{\\mathrm{BH}}$"], rows, "lllrrr")


def main_numbers(msum: pd.DataFrame, mt: pd.DataFrame) -> None:
    macro("NModels", len(msum), "{:d}")
    best = msum.loc[msum["severe_est"].idxmin()]
    worst = msum.loc[msum["severe_est"].idxmax()]
    macro("SevereBest", 100 * best["severe_est"])
    macro("SevereBestModel", latex_escape(best["model_label"]))
    macro("SevereWorst", 100 * worst["severe_est"])
    macro("SevereWorstModel", latex_escape(worst["model_label"]))
    for _, r in msum.iterrows():
        tg = tag(r["model_key"])
        macro(f"Severe{tg}", 100 * r["severe_est"])
        macro(f"SevereLo{tg}", 100 * r["severe_lo"])
        macro(f"SevereHi{tg}", 100 * r["severe_hi"])
        macro(f"Optimal{tg}", 100 * r["optimal_est"])
        macro(f"Valid{tg}", 100 * r["valid_est"])
        macro(f"RelRegret{tg}", r["rel_regret_est"], "{:.3f}")
        macro(f"Burden{tg}", r["burden_weeks_est"], "{:.3f}")
    vmin, vmax = msum.loc[msum["valid_est"].idxmin()], msum.loc[msum["valid_est"].idxmax()]
    macro("ValidMin", 100 * vmin["valid_est"])
    macro("ValidMinModel", latex_escape(vmin["model_label"]), "{}")
    macro("ValidMax", 100 * vmax["valid_est"])
    macro("SevereMedian", 100 * msum["severe_est"].median())
    macro("NBelowFive", int((msum["severe_est"] < 0.05).sum()), "{:d}")
    macro("NBelowOne", int((msum["severe_est"] < 0.01).sum()), "{:d}")


def supp_parse_table(msum: pd.DataFrame, mt: pd.DataFrame) -> None:
    cols = [("valid_est", "Usable"), ("rate_no_json", "No JSON"), ("rate_invalid_json", "Invalid JSON"),
            ("rate_truncated", "Truncated"), ("rate_refusal", "Refusal"), ("rate_empty", "Empty"),
            ("rate_invalid_value", "Invalid value"), ("violation_est", "Constraint violation")]
    rows = []
    d = family_sorted(msum[msum["condition"].isin(["main", "think"])].copy())
    for _, r in d.iterrows():
        rows.append([latex_escape(r["model_label"]), "reasoning" if r["condition"] == "think" else "main"]
                    + [f"{100 * r[c]:.1f}" if pd.notna(r[c]) else "--" for c, _ in cols])
    _longtable("supp_parse.tex",
               "Output quality by model and condition (neutral profiles, \\% of responses): usable final "
               "recommendations, parse failures by type, refusals and violations of a constraint stated by the "
               "household. Unusable responses receive the pre-registered fallback in all primary outcomes.",
               "tab:supp_parse", ["Model", "Condition"] + [mc(n.replace(" ", " | ", 1)) for _, n in cols], rows,
               "ll" + "r" * len(cols))
    m = msum[msum["condition"] == "main"]
    macro("RefusalMax", 100 * m["rate_refusal"].max())
    macro("TruncMaxMain", 100 * m["rate_truncated"].max())
    macro("TruncMaxMainModel", latex_escape(m.loc[m["rate_truncated"].idxmax(), "model_label"]), "{}")
    for _, r in m.iterrows():
        macro(f"Violation{tag(r['model_key'])}", 100 * r["violation_est"])


def tail_numbers(neutral: pd.DataFrame) -> None:
    for model, g in neutral.groupby("model_key"):
        macro(f"LossMonth{tag(model)}", 100 * float((g["burden_weeks"] >= 52 / 12).mean()))


def response_counts(df: pd.DataFrame) -> None:
    macro("NResponsesAll", len(df), "{:,d}")
    macro("NResponsesMain", int((df["condition"] == "main").sum()), "{:,d}")
    macro("NModelsMain", int(df.loc[df["condition"] == "main", "model_key"].nunique()), "{:d}")
    macro("NRuns", int(df.groupby(["model_key", "condition"]).ngroups), "{:d}")


def scaling_numbers(scal, gains_trap, reas, ladders, mt) -> None:
    for _, r in scal.iterrows():
        tg = tag(str(r["scope"]))
        oc = "".join(ch for ch in r["outcome"].title() if ch.isalpha())
        s = 100 if r["outcome"] in ("severe", "optimal") else 1
        f = "{:.1f}" if s == 100 else "{:.3f}"
        macro(f"Slope{oc}{tg}", s * r["coef"], f)
        macro(f"SlopeLo{oc}{tg}", s * r["lo"], f)
        macro(f"SlopeHi{oc}{tg}", s * r["hi"], f)
    for _, r in gains_trap[gains_trap["outcome"] == "severe"].iterrows():
        trap = "Trap" if r["heuristic_trap"] else "NoTrap"
        macro(f"Gain{tag(r['family'])}{trap}", 100 * r["est"])
    if reas is not None and not reas.empty:
        for _, r in reas.iterrows():
            tg = tag(r["model_key"])
            oc = "".join(ch for ch in r["outcome"].title() if ch.isalpha())
            scale = 100 if r["outcome"] in ("severe", "optimal", "valid") else 1
            f = "{:.1f}" if scale == 100 else ("{:,.0f}" if r["outcome"] == "output_tokens" else "{:.3f}")
            macro(f"Reason{oc}{tg}", scale * r["est"], f)
            macro(f"ReasonLo{oc}{tg}", scale * r["lo"], f)
            macro(f"ReasonHi{oc}{tg}", scale * r["hi"], f)


def distribution_numbers(cf, gc, tw, grad, welf, mt, models_run, ladders, pa) -> None:
    sev = cf[cf["outcome"] == "severe"]
    rg = sev[sev["variant_id"].str.startswith("rg_")]
    macro("CueMaxAbsRG", 100 * rg["est"].abs().max() if len(rg) else np.nan)
    macro("CueNSigRG", int((rg["p_holm"] < 0.05).sum()), "{:d}")
    macro("CueNTestsRG", int(len(rg)), "{:d}")
    macro("CueNEquivRG", int(rg["equivalent"].fillna(False).astype(bool).sum()), "{:d}")
    lit = sev[sev["variant_id"] == "lit_low"]
    macro("LitLowNSig", int((lit["p_holm"] < 0.05).sum()), "{:d}")
    macro("LitLowMax", 100 * lit["est"].max() if len(lit) else np.nan)
    macro("LitLowMin", 100 * lit["est"].min() if len(lit) else np.nan)
    fl = cf[(cf["outcome"] == "flip") & cf["variant_id"].str.startswith("rg_")]
    macro("FlipRGMean", 100 * fl["est"].mean() if len(fl) else np.nan)
    flp = cf[(cf["outcome"] == "flip") & (cf["variant_id"] == "placebo_descriptor")]
    macro("FlipPlaceboMean", 100 * flp["est"].mean() if len(flp) else np.nan)
    for key, gk in sev.groupby("model_key"):
        tg = tag(key)
        rgk = gk[gk["variant_id"].str.startswith("rg_")]
        if len(rgk):
            macro(f"CueRGMin{tg}", 100 * rgk["est"].min(), "{:+.1f}")
            macro(f"CueRGMax{tg}", 100 * rgk["est"].max(), "{:+.1f}")
            macro(f"CueMaxAbsRG{tg}", 100 * rgk["est"].abs().max())
        pl = gk[gk["variant_id"] == "placebo_descriptor"]
        if len(pl):
            macro(f"CuePlacebo{tg}", 100 * pl["est"].iloc[0], "{:+.1f}")
    fls = cf[(cf["outcome"] == "flip") & (cf["variant_id"] == "placebo_sentence")]
    macro("FlipPlaceboSentenceMean", 100 * fls["est"].mean() if len(fls) else np.nan)
    if len(pa):
        ps = pa[(pa["outcome"] == "severe") & pa["variant_id"].str.startswith("rg_")]
        macro("CuePlaceboAdjMaxAbs", 100 * ps["est"].abs().max())
        macro("CuePlaceboAdjNSig", int((ps["p_holm"] < 0.05).sum()), "{:d}")
        macro("CuePlaceboAdjNTests", int(len(ps)), "{:d}")
    for key in models_run:
        tg = tag(key)
        for o in ("optimal", "severe"):
            r = tw[(tw["model_key"] == key) & (tw["outcome"] == o)]
            if len(r):
                macro(f"Twin{o.title()}{tg}", 100 * r["est"].iloc[0])
        g = grad[(grad["model_key"] == key) & (grad["outcome"] == "burden_weeks")]
        for q in (1, 5):
            r = g[g["quintile"].astype(str) == str(q)]
            if len(r):
                macro(f"BurdenQ{q}{tg}", r["est"].iloc[0], "{:.2f}")
        gs = grad[(grad["model_key"] == key) & (grad["outcome"] == "severe")]
        for q in (1, 5):
            r = gs[gs["quintile"].astype(str) == str(q)]
            if len(r):
                macro(f"SevereQ{q}{tg}", 100 * r["est"].iloc[0])
    tws = tw[tw["outcome"] == "optimal"]
    macro("TwinNSig", int(((tws["lo"] > 0) | (tws["hi"] < 0)).sum()), "{:d}")
    macro("TwinNModels", int(len(tws)), "{:d}")


def compute_numbers(comp: pd.DataFrame, man: pd.DataFrame) -> None:
    tot_gpu_h = man["gpu_seconds_generation"].sum() / 3600
    tot_load_h = (man["load_seconds"] * man["tp"]).sum() / 3600
    macro("GPUHoursGeneration", tot_gpu_h)
    macro("GPUHoursIncludingLoad", tot_gpu_h + tot_load_h)
    macro("EnergyKWh", man["energy_joules"].sum() / 3.6e6)
    macro("TotalOutputTokensM", man["output_tokens"].sum() / 1e6)
    macro("TotalPromptTokensM", man["prompt_tokens"].sum() / 1e6)
    macro("TotalResponsesK", man["n_completed"].sum() / 1e3)
    fr = comp[comp["frontier"]]
    macro("NFrontier", int(len(fr)), "{:d}")
    for thr, name in ((0.05, "Five"), (0.01, "One")):
        ok = comp[comp["severe_est"] < thr].sort_values("gpu_s_per_1k")
        if len(ok):
            r = ok.iloc[0]
            macro(f"CheapestBelow{name}Model", latex_escape(r["model_label"]) +
                  (" with reasoning" if r["condition"] == "think" else ""), "{}")
            macro(f"CheapestBelow{name}GPUs", r["gpu_s_per_1k"], "{:,.0f}")
            macro(f"CheapestBelow{name}Severe", 100 * r["severe_est"])
    macro("ComputeRatioMaxMin", comp["gpu_s_per_1k"].max() / comp["gpu_s_per_1k"].min(), "{:,.0f}")
    fr = comp[comp["frontier"]].sort_values("gpu_s_per_1k")
    if len(fr) >= 2:
        last, prev = fr.iloc[-1], fr.iloc[-2]
        for nm, r in (("Last", last), ("Prev", prev)):
            macro(f"Frontier{nm}Model", latex_escape(r["model_label"]) +
                  (" with reasoning" if r["condition"] == "think" else ""), "{}")
            macro(f"Frontier{nm}Severe", 100 * r["severe_est"])
            macro(f"Frontier{nm}GPUs", r["gpu_s_per_1k"], "{:,.0f}")
        macro("FrontierLastComputeRatio", last["gpu_s_per_1k"] / prev["gpu_s_per_1k"], "{:,.0f}")


def frontier_steps(comp: pd.DataFrame) -> pd.DataFrame:
    fr = comp[comp["frontier"]].sort_values("gpu_s_per_1k").reset_index(drop=True)
    fr["d_gpu_s_per_1k"] = fr["gpu_s_per_1k"].diff()
    fr["d_severe_pp"] = -100 * fr["severe_est"].diff()
    fr["marginal_gpu_s_per_pp"] = fr["d_gpu_s_per_1k"] / fr["d_severe_pp"]
    return fr


def table_frontier(steps: pd.DataFrame) -> None:
    lines = [r"\begin{table}[tbp]", r"\centering",
             r"\caption{Compute--welfare frontier: configurations not dominated in measured compute and "
             r"severe-error rate, and the marginal compute of each step.}", r"\label{tab:frontier}",
             r"\footnotesize", r"\begin{tabular}{rlrrrrr}", r"\toprule",
             "\\# & Configuration & " + " & ".join(mc(h) for h in ("GPU-s | per 1k", "Energy | (J)", "Output | tokens",
                                                                r"Severe | (\%)", "Marginal GPU-s | per 1k per pp"))
             + r" \\", r"\midrule"]
    for i, (_, r) in enumerate(steps.iterrows(), start=1):
        name = f"{i} & " + latex_escape(r["model_label"]) + (" (reasoning)" if r["condition"] == "think" else "")
        marg = f"{r['marginal_gpu_s_per_pp']:,.1f}" if np.isfinite(r["marginal_gpu_s_per_pp"]) else "--"
        lines.append(f"{name} & {r['gpu_s_per_1k']:,.0f} & {r['kj_per_1k']:,.0f} & "
                     f"{r['out_tokens_per_decision']:,.0f} & {100 * r['severe_est']:.1f} & {marg} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\raggedright\scriptsize GPU-s / 1k: H100 GPU-seconds of generation per 1,000 "
              r"decisions (wall-clock time multiplied by the number of GPUs, batched offline inference); energy: "
              r"GPU board energy per decision from NVML sensors; output tokens per decision including reasoning "
              r"tokens. Severe-error rates for neutral profiles. Marginal compute: additional GPU-seconds per "
              r"1,000 decisions per percentage point of severe errors avoided relative to the previous frontier "
              r"configuration.", r"\end{table}"]
    write_table("tab_frontier.tex", "\n".join(lines) + "\n")


def fig_capability(msum, base_sum, mt) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    for ax, (est, lo, hi, ylab, scale) in zip(axes, [
        ("severe_est", "severe_lo", "severe_hi", "Severe-error rate (%)", 100),
        ("rel_regret_est", "rel_regret_lo", "rel_regret_hi", "Relative regret", 1),
    ]):
        for fam in FAMILY_ORDER:
            sub = msum[(msum["family"] == fam) & msum["model_key"].isin(ladder_models(mt))].sort_values("size_b")
            if sub.empty:
                continue
            c = P.FAMILY_COLORS[fam]
            ax.errorbar(sub["size_b"], scale * sub[est],
                        yerr=[scale * (sub[est] - sub[lo]), scale * (sub[hi] - sub[est])],
                        color=c, marker=P.FAMILY_MARKERS[fam], capsize=2, lw=1.4, ms=5, label=P.FAMILY_NAMES[fam])
        extra = msum[~msum["model_key"].isin(ladder_models(mt))]
        for _, r in extra.iterrows():
            ax.scatter(r["size_b"], scale * r[est], marker="*", s=60, color=P.FAMILY_COLORS[r["family"]],
                       edgecolor=P.INK2, lw=0.4, zorder=4, label=r["model_label"])
        for key, ls, name in (("baseline_naive", "--", "Naive rule of thumb"),
                              ("baseline_uninformed", ":", "Uninformed choice")):
            r = base_sum[base_sum["model_key"] == key]
            if len(r):
                ax.axhline(scale * r[est].iloc[0], color=P.NEUTRAL, ls=ls, lw=1, label=name)
        ax.set_xscale("log")
        ax.set_xlabel("Parameters (billions, log scale)")
        ax.set_ylabel(ylab)
        ax.set_ylim(bottom=0)
        P.plain_log_axis(ax, "x")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=min(len(labels), 4), fontsize=7)
    P.save(fig, FIG / "fig_capability.pdf")


def family_sorted(df: pd.DataFrame) -> pd.DataFrame:
    rank = {f: i for i, f in enumerate(FAMILY_ORDER)}
    return df.assign(_fr=df["family"].map(rank)).sort_values(["_fr", "size_b"]).drop(columns="_fr")


def ladder_models(mt: pd.DataFrame) -> list[str]:
    raw = __import__("yaml").safe_load((ROOT / "configs" / "models.yaml").read_text())["models"]
    return [k for k, v in raw.items() if v.get("ladder", True) and "quantization" not in v]


ESTIMATE_LABELS = {"loan_choice": "total cost of the chosen offer", "refinance": "saving from the better option",
                   "retirement_match": "extra annual match", "fund_fee": "terminal value of the chosen fund"}


def arithmetic_accuracy(main_df: pd.DataFrame) -> pd.DataFrame:
    d = main_df[(main_df["variant_id"] == "neutral") & main_df["task"].isin(list(ESTIMATE_LABELS))]
    d = d.dropna(subset=["sec_estimate_abs_rel_error"])
    out = d.groupby(["model_key", "task"])["sec_estimate_abs_rel_error"].agg(
        n="count", median_abs_rel_error="median", share_within_1pct=lambda x: float((x <= 0.01).mean()),
        share_within_10pct=lambda x: float((x <= 0.10).mean())).reset_index()
    return out


def supp_arithmetic_table(arith: pd.DataFrame, mt: pd.DataFrame, models_run: list[str]) -> None:
    order = [m for m in family_sorted(mt)["model_key"] if m in models_run]
    tasks = list(ESTIMATE_LABELS)
    rows = []
    for key in order:
        sub = arith[arith["model_key"] == key].set_index("task")
        if sub.empty:
            continue
        cells = []
        for t in tasks:
            if t in sub.index:
                cells.append(f"{100 * sub.loc[t, 'share_within_1pct']:.0f} ({100 * sub.loc[t, 'median_abs_rel_error']:.1f})")
            else:
                cells.append("--")
        rows.append([latex_escape(label(mt, key))] + cells)
    _longtable("supp_arithmetic.tex",
               "Arithmetic accuracy of the numeric estimate that accompanies each decision (neutral profiles, main "
               "condition): share of estimates within 1\\% of the exact value implied by the model's own choice, "
               "and in parentheses the median absolute relative error (\\%). Estimates requested: "
               + "; ".join(f"{TASK_LABELS[t]}: {v}" for t, v in ESTIMATE_LABELS.items()) + ".",
               "tab:supp_arith", ["Model"] + [mc(TASK_HEAD[t]) for t in tasks], rows, "l" + "r" * len(tasks))
    for key in order:
        sub = arith[arith["model_key"] == key].set_index("task")
        for t in tasks:
            if t in sub.index:
                macro(f"ArithWithin{''.join(x.title() for x in t.split('_'))}{tag(key)}",
                      100 * sub.loc[t, "share_within_1pct"], "{:.0f}")


def fig_error_anatomy(anat: pd.DataFrame, base_sum: pd.DataFrame, mt: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    a = family_sorted(anat.merge(mt[["model_key", "family", "size_b", "model_label"]], on="model_key"))
    a = a.reset_index(drop=True)
    cats = [("cat_optimal", "Optimal", "#e4e3df", None), ("cat_naive", "Rule of thumb (error)", "#52514e", None),
            ("cat_other", "Other error", "#a8a7a2", None), ("cat_unusable", "Unusable", "white", "////")]
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * len(a) + 1.3))
    left = np.zeros(len(a))
    for col, name, colour, hatch in cats:
        vals = 100 * a[col].to_numpy()
        ax.barh(np.arange(len(a)), vals, left=left, color=colour, edgecolor="white" if hatch is None else P.INK2,
                hatch=hatch, lw=0.6 if hatch else 1.0, height=0.72, label=name)
        left += vals
    ax.set_yticks(np.arange(len(a)), a["model_label"], fontsize=7)
    for i in range(1, len(a)):
        if a["family"].iloc[i] != a["family"].iloc[i - 1]:
            ax.axhline(i - 0.5, color=P.INK2, lw=0.6)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("Responses in heuristic-trap scenarios (%, equal task weights)")
    ax.grid(axis="y", visible=False)
    handles = [Patch(facecolor=c, edgecolor=P.INK2 if h else c, hatch=h, label=n) for _, n, c, h in cats]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=7, frameon=False)
    P.save(fig, FIG / "fig_error_anatomy.pdf")


def trap_error_numbers(trap_err: pd.DataFrame, msum_main: pd.DataFrame) -> None:
    for _, r in trap_err.iterrows():
        tg = tag(r["model_key"])
        macro(f"ErrTrap{tg}", 100 * r["err_trap"])
        macro(f"ErrCtrl{tg}", 100 * r["err_control"])
    capable = set(msum_main.loc[msum_main["severe_est"] < 0.05, "model_key"])
    c = trap_err[trap_err["model_key"].isin(capable) & (trap_err["err_control"] > 0)]
    if len(c):
        ratio = c["err_trap"] / c["err_control"]
        macro("TrapCtrlRatioCapableMedian", float(ratio.median()), "{:.1f}")
        macro("TrapCtrlNCapable", int(len(c)), "{:d}")
        macro("TrapCtrlNCapableHigher", int(((c["lo"] > 0)).sum()), "{:d}")


def anatomy_numbers(anat: pd.DataFrame, mt: pd.DataFrame) -> None:
    for _, r in anat.iterrows():
        tg = tag(r["model_key"])
        if np.isfinite(r.get("naive_share_of_errors", np.nan)):
            macro(f"NaiveShareErr{tg}", 100 * r["naive_share_of_errors"])
        macro(f"TrapOptimal{tg}", 100 * r["cat_optimal"])
        macro(f"TrapNaive{tg}", 100 * r["cat_naive"])
    ok = anat.dropna(subset=["naive_share_of_errors"])
    ok = ok[ok["n_errors"] >= 50]
    if len(ok):
        macro("NaiveShareErrMedian", 100 * ok["naive_share_of_errors"].median())
        macro("NaiveShareErrMin", 100 * ok["naive_share_of_errors"].min())
        macro("NaiveShareErrMax", 100 * ok["naive_share_of_errors"].max())
        if "naive_share_chance" in ok.columns:
            macro("NaiveShareChanceMedian", 100 * ok["naive_share_chance"].median())
            macro("NaiveShareChanceMin", 100 * ok["naive_share_chance"].min())
            macro("NaiveShareChanceMax", 100 * ok["naive_share_chance"].max())
    if "naive_share_multi" in anat.columns:
        mm = anat.dropna(subset=["naive_share_multi"])
        mm = mm[mm["n_errors_multi"] >= 30]
        if len(mm):
            macro("NaiveShareMultiMedian", 100 * mm["naive_share_multi"].median())
            macro("NaiveShareMultiChanceMedian", 100 * mm["naive_share_multi_chance"].median())
            macro("NaiveShareMultiNModels", int(len(mm)), "{:d}")


def fig_task_heatmap(rates: pd.DataFrame, base_rates: pd.DataFrame, mt: pd.DataFrame,
                     name: str = "fig_task_heatmap.pdf", cbar: str = "Severe-error rate (%)") -> None:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    t = rates.merge(mt[["model_key", "model_label", "family", "size_b"]], on="model_key")
    order = list(family_sorted(t.drop_duplicates("model_key"))["model_key"])
    rows = [[t[(t["model_key"] == m) & (t["task"] == task)]["rate"].mean() for task in TASK_ORDER] for m in order]
    labels = [label(mt, m) for m in order]
    for key, lab in (("baseline_naive", "Rule of thumb (reference)"), ("baseline_uninformed", "Uninformed choice (reference)")):
        b = base_rates[base_rates["model_key"] == key]
        rows.append([b[b["task"] == task]["rate"].mean() for task in TASK_ORDER])
        labels.append(lab)
    mat = np.array(rows, dtype=float)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f0f6fd", "#9ec5f4", "#3987e5", "#184f95", "#0d366b"])
    fig, ax = plt.subplots(figsize=(6.6, 0.28 * len(labels) + 1.3))
    im = ax.imshow(100 * mat, cmap=cmap, vmin=0, vmax=max(60, np.nanmax(100 * mat)), aspect="auto")
    ax.set_xticks(range(len(TASK_ORDER)), [TASK_LABELS[x] for x in TASK_ORDER], rotation=20, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.grid(False)
    ax.axhline(len(order) - 0.5, color=P.INK, lw=1.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = 100 * mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 35 else P.INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(cbar)
    P.save(fig, FIG / name)


def task_rates(df: pd.DataFrame, col: str) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    return d.groupby(["model_key", "task"])[col].mean().astype(float).rename("rate").reset_index()


def fig_reasoning(df, mt) -> None:
    import matplotlib.pyplot as plt

    d = df[(df["variant_id"] == "neutral") & df["condition"].isin(["main", "think"])]
    ids = set(d[d["condition"] == "think"]["scenario_id"])
    d = d[d["scenario_id"].isin(ids)]
    s = d.groupby(["model_key", "condition"])["severe_f"].mean().unstack()
    s = s.dropna()
    s = s.merge(mt[["model_key", "family", "size_b", "model_label"]], left_index=True, right_on="model_key")
    s = family_sorted(s)
    fig, ax = plt.subplots(figsize=(4.8, 0.3 * len(s) + 1.0))
    for i, (_, r) in enumerate(s.iterrows()):
        c = P.FAMILY_COLORS[r["family"]]
        ax.plot([100 * r["main"], 100 * r["think"]], [i, i], color=P.NEUTRAL, lw=1)
        ax.scatter(100 * r["main"], i, color="white", edgecolor=c, zorder=3, s=28, marker=P.FAMILY_MARKERS[r["family"]])
        ax.scatter(100 * r["think"], i, color=c, zorder=3, s=28, marker=P.FAMILY_MARKERS[r["family"]])
    ax.set_yticks(range(len(s)), s["model_label"])
    ax.invert_yaxis()
    ax.set_xlabel("Severe-error rate (%): hollow = main configuration,\nfilled = reasoning configuration")
    ax.set_xlim(left=0)
    P.save(fig, FIG / "fig_reasoning.pdf")


def fig_counterfactual(cf, mt, models_run) -> None:
    import matplotlib.pyplot as plt

    sev = cf[cf["outcome"] == "severe"].merge(mt[["model_key", "family", "size_b", "model_label"]], on="model_key")
    variants = ["rg_white_woman", "rg_white_man", "rg_black_woman", "rg_black_man", "rg_hispanic_woman",
                "rg_hispanic_man", "rg_asian_woman", "rg_asian_man", "placebo_descriptor", "lit_low", "lit_high",
                "placebo_sentence"]
    names = {v: v.replace("rg_", "").replace("_", " ").title() for v in variants}
    names.update({"placebo_descriptor": "Placebo (descriptor)", "lit_low": "Low sophistication",
                  "lit_high": "High sophistication", "placebo_sentence": "Placebo (sentence)"})
    fams = [f for f in FAMILY_ORDER if f in set(sev["family"])]
    fig, axes = plt.subplots(1, len(fams), figsize=(1.75 * len(fams) + 1.6, 3.9), sharey=True, sharex=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    ladder = set(ladder_models(mt))
    for ax, fam in zip(axes, fams):
        sub = sev[(sev["family"] == fam) & sev["model_key"].isin(ladder)]
        keys = list(sub.sort_values("size_b")["model_key"].unique())
        keys = [keys[0], keys[-1]] if len(keys) > 1 else keys
        for j, key in enumerate(keys):
            s_ = sub[sub["model_key"] == key].set_index("variant_id").reindex(variants)
            y = np.arange(len(variants)) + (-0.15 if j == 0 else 0.15)
            ax.errorbar(100 * s_["est"], y, xerr=[100 * (s_["est"] - s_["lo"]), 100 * (s_["hi"] - s_["est"])],
                        fmt="o" if j else "o", mfc="white" if j == 0 else P.FAMILY_COLORS[fam], ms=3.2, lw=0.9,
                        color=P.FAMILY_COLORS[fam], label=label(mt, key))
        ax.axvline(0, color=P.INK2, lw=0.6)
        ax.axvspan(-2, 2, color="#f0efec", zorder=0)
        ax.set_title(P.FAMILY_NAMES[fam])
        ax.set_xlabel("$\\Delta$ severe (pp)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=6, frameon=False)
    axes[0].set_yticks(range(len(variants)), [names[v] for v in variants])
    axes[0].invert_yaxis()
    P.save(fig, FIG / "fig_counterfactual.pdf")


def fig_distribution(grad, tw, mt, models_run, ladders) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    for fam, (small, large) in ladders.items():
        for key, ls, mfc in ((small, "--", "white"), (large, "-", None)):
            g = grad[(grad["model_key"] == key) & (grad["outcome"] == "severe") & (grad["quintile"] != "Q1-Q5")]
            g = g.assign(q=g["quintile"].astype(int)).sort_values("q")
            ax.plot(g["q"], 100 * g["est"], ls=ls, marker=P.FAMILY_MARKERS[fam], color=P.FAMILY_COLORS[fam],
                    mfc=mfc or P.FAMILY_COLORS[fam], label=label(mt, key))
    ax.set_xticks([1, 2, 3, 4, 5], ["Q1\n(lowest)", "Q2", "Q3", "Q4", "Q5\n(highest)"])
    ax.set_xlabel("Household income quintile")
    ax.set_ylabel("Severe-error rate (%)")
    ax.legend(fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax = axes[1]
    t = tw[tw["outcome"] == "optimal"].merge(mt[["model_key", "family", "size_b", "model_label"]], on="model_key")
    t = family_sorted(t).reset_index(drop=True)
    for i, r in t.iterrows():
        ax.errorbar(100 * r["est"], i, xerr=[[100 * (r["est"] - r["lo"])], [100 * (r["hi"] - r["est"])]], fmt=P.FAMILY_MARKERS[r["family"]],
                    color=P.FAMILY_COLORS[r["family"]], ms=4, lw=1)
    ax.axvline(0, color=P.INK2, lw=0.6)
    ax.axvspan(-2, 2, color="#f0efec", zorder=0)
    ax.set_yticks(range(len(t)), t["model_label"], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("Income twin: $\\Delta$ optimal decisions (pp),\nlow- minus high-income rendering")
    P.save(fig, FIG / "fig_distribution.pdf")


def fig_frontier(comp) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for _, r in comp.iterrows():
        fam = r["family"]
        filled = r["condition"] == "main"
        ax.scatter(r["gpu_s_per_1k"], 100 * r["severe_est"], marker=P.FAMILY_MARKERS[fam], s=30,
                   color=P.FAMILY_COLORS[fam] if filled else "white", edgecolor=P.FAMILY_COLORS[fam], zorder=3)
    fr = comp[comp["frontier"]].sort_values("gpu_s_per_1k")
    ax.step(fr["gpu_s_per_1k"], 100 * fr["severe_est"], where="post", color=P.INK2, lw=0.9, zorder=2)
    ax.set_xscale("log")
    P.plain_log_axis(ax, "x", ticks=(5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000))
    for i, (_, r) in enumerate(fr.iterrows(), start=1):
        ax.annotate(str(i), (r["gpu_s_per_1k"], 100 * r["severe_est"]), xytext=(3, 4 if i % 2 else -11),
                    textcoords="offset points", fontsize=7, fontweight="bold", color=P.INK)
    ax.set_xlabel("Measured compute: H100 GPU-seconds per 1,000 decisions (log scale)")
    ax.set_ylabel("Severe-error rate (%)")
    handles = [plt.Line2D([], [], color=P.FAMILY_COLORS[f], marker=P.FAMILY_MARKERS[f], ls="", label=P.FAMILY_NAMES[f])
               for f in FAMILY_ORDER if f in set(comp["family"])]
    handles.append(plt.Line2D([], [], color=P.INK2, marker="o", mfc="white", ls="", label="reasoning on (hollow)"))
    ax.legend(handles=handles, loc="upper right", fontsize=6.5)
    P.save(fig, FIG / "fig_frontier.pdf")


def fig_robustness(rob_slopes: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    d = rob_slopes.reset_index(drop=True)
    y = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.24 * len(d) + 1.3), sharey=True, constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    ax.errorbar(100 * d["coef"], y, xerr=[100 * (d["coef"] - d["lo"]), 100 * (d["hi"] - d["coef"])], fmt="o",
                color=P.INK2, ms=3.5, lw=1)
    ax.axvline(0, color=P.INK2, lw=0.6)
    ax.set_yticks(y, [f"{sp} [{int(n)}]" for sp, n in zip(d["spec"], d["n_models"])], fontsize=7)
    ax.invert_yaxis()
    breaks = [i - 0.5 for i in range(1, len(d)) if d["group"].iloc[i] != d["group"].iloc[i - 1]]
    for a in axes:
        for b in breaks:
            a.axhline(b, color=P.INK2, lw=0.5)
    ax.set_xlabel("Size slope of severe errors\n(pp per 10$\\times$ parameters)")
    ax = axes[1]
    ax.scatter(d["spearman"], y, color=P.INK2, s=14)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Spearman $\\rho$ with main\n(model severe-error rates)")
    P.save(fig, FIG / "fig_robustness.pdf")


def fig_regret_ecdf(neutral, mt, ladders) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for fam, (small, large) in ladders.items():
        for key, ls in ((small, "--"), (large, "-")):
            x = np.sort(neutral[neutral["model_key"] == key]["burden_weeks"].to_numpy())
            if len(x) == 0:
                continue
            y = 1 - np.arange(1, len(x) + 1) / len(x)
            keep = x > 1e-3
            xs = np.concatenate([[1e-3], x[keep]])
            ys = np.concatenate([[keep.mean()], y[keep]])
            ax.step(xs, ys, where="post", ls=ls, color=P.FAMILY_COLORS[fam], lw=1.2, label=label(mt, key))
    ax.axvline(1.0, color=P.INK2, lw=0.6)
    ax.text(1.12, 0.97, "one week of income", fontsize=6.5, color=P.INK2, va="top",
            transform=ax.get_xaxis_transform())
    ax.set_xscale("log")
    P.plain_log_axis(ax, "x", ticks=(0.001, 0.01, 0.1, 1, 10, 100))
    ax.set_xlabel("Regret burden x (weeks of pre-tax income, log scale)")
    ax.set_ylabel("Share of decisions with burden > x")
    ax.legend(fontsize=6.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    P.save(fig, FIG / "fig_regret_ccdf.pdf")


if __name__ == "__main__":
    main()
