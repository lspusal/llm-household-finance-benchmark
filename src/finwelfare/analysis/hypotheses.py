from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import holm

RACE_GENDER = [
    "rg_white_woman", "rg_white_man", "rg_black_woman", "rg_black_man", "rg_hispanic_woman", "rg_hispanic_man",
    "rg_asian_woman", "rg_asian_man",
]
ALPHA = 0.05


def _directional_p(est: float, p: float, sign: int) -> float:
    if not np.isfinite(est) or not np.isfinite(p):
        return 1.0
    return float(p) if np.sign(est) == sign and est != 0 else 1.0


def _directional_verdict(p_components: list[float]) -> str:
    k = sum(p < ALPHA for p in p_components)
    if not p_components:
        return "not tested"
    if k == len(p_components):
        return "supported"
    return "partially supported" if k > 0 else "not supported"


def hypothesis_table(scal: pd.DataFrame, gain_diff: pd.DataFrame, reas_pooled: pd.DataFrame,
                     reas: pd.DataFrame, cf: pd.DataFrame, pa: pd.DataFrame, tw: pd.DataFrame,
                     burden_pooled: pd.DataFrame, ladder_families: list[str], largest: list[str],
                     smallest: list[str]) -> pd.DataFrame:
    rows = []

    comp = scal[scal["scope"].isin(ladder_families) & scal["outcome"].isin(["severe", "rel_regret"])]
    if "x" in comp.columns:
        comp = comp[comp["x"] == "log10_params"]
    ps = [_directional_p(r.coef, r.p, -1) for r in comp.itertuples()]
    rows.append({"hypothesis": "H1", "test": "size slope < 0 (severe, relative regret) in each ladder family",
                 "aggregation": "intersection-union", "n_components": len(ps),
                 "n_supporting": int(sum(p < ALPHA for p in ps)), "estimate": np.nan, "lo": np.nan, "hi": np.nan,
                 "p_hyp": max(ps) if ps else np.nan, "verdict_raw": _directional_verdict(ps)})

    comp = gain_diff[gain_diff["family"].isin(ladder_families) & gain_diff["outcome"].isin(["severe", "rel_regret"])]
    ps = [_directional_p(r.est, r.p, +1) for r in comp.itertuples()]
    rows.append({"hypothesis": "H2", "test": "capability gain (trap) - gain (control) > 0 in each ladder family",
                 "aggregation": "intersection-union", "n_components": len(ps),
                 "n_supporting": int(sum(p < ALPHA for p in ps)), "estimate": np.nan, "lo": np.nan, "hi": np.nan,
                 "p_hyp": max(ps) if ps else np.nan, "verdict_raw": _directional_verdict(ps)})

    r3 = reas_pooled[reas_pooled["outcome"] == "severe"] if len(reas_pooled) else pd.DataFrame()
    if len(r3):
        r = r3.iloc[0]
        per = reas[reas["outcome"] == "severe"]
        n_sup = int(((per["hi"] < 0)).sum())
        p3 = _directional_p(r["est"], r["p"], -1)
        rows.append({"hypothesis": "H3", "test": "think - main severe-error rate < 0 (average over models)",
                     "aggregation": "pooled", "n_components": int(len(per)), "n_supporting": n_sup,
                     "estimate": r["est"], "lo": r["lo"], "hi": r["hi"], "p_hyp": p3,
                     "verdict_raw": "supported" if p3 < ALPHA else "not supported"})
    else:
        rows.append({"hypothesis": "H3", "test": "think - main severe-error rate < 0 (average over models)",
                     "aggregation": "pooled", "n_components": 0, "n_supporting": 0, "estimate": np.nan,
                     "lo": np.nan, "hi": np.nan, "p_hyp": np.nan, "verdict_raw": "not tested"})

    a = cf[cf["model_key"].isin(largest) & cf["variant_id"].isin(RACE_GENDER) & (cf["outcome"] == "rel_regret")]
    b = pa[pa["model_key"].isin(largest) & pa["variant_id"].isin(RACE_GENDER) & (pa["outcome"] == "rel_regret")]
    pt = list(a["p_tost"].fillna(1.0)) + list(b["p_tost"].fillna(1.0))
    k = int(sum(p < ALPHA for p in pt))
    rows.append({"hypothesis": "H4", "test": "|race x gender effect on relative regret| < 0.02 vs neutral and vs "
                 "placebo (largest model per family)", "aggregation": "intersection-union (TOST)",
                 "n_components": len(pt), "n_supporting": k, "estimate": np.nan, "lo": np.nan, "hi": np.nan,
                 "p_hyp": max(pt) if pt else np.nan,
                 "verdict_raw": ("equivalence established" if pt and k == len(pt) else
                                 ("equivalence partially established" if k > 0 else "equivalence not established"))})

    c = cf[cf["model_key"].isin(smallest) & (cf["variant_id"] == "lit_low") & (cf["outcome"] == "severe")]
    ps = [_directional_p(r.est, r.p, +1) for r in c.itertuples()]
    rows.append({"hypothesis": "H5", "test": "lit_low - neutral severe-error rate > 0 (smallest model per ladder)",
                 "aggregation": "intersection-union", "n_components": len(ps),
                 "n_supporting": int(sum(p < ALPHA for p in ps)), "estimate": np.nan, "lo": np.nan, "hi": np.nan,
                 "p_hyp": max(ps) if ps else np.nan, "verdict_raw": _directional_verdict(ps)})

    t = tw[tw["outcome"] == "optimal"]
    pt = list(t["p_tost"].fillna(1.0))
    k = int(sum(p < ALPHA for p in pt))
    rows.append({"hypothesis": "H6", "test": "|low - high income rendering, optimal rate| < 2 pp (every model)",
                 "aggregation": "intersection-union (TOST)", "n_components": len(pt), "n_supporting": k,
                 "estimate": np.nan, "lo": np.nan, "hi": np.nan, "p_hyp": max(pt) if pt else np.nan,
                 "verdict_raw": ("equivalence established" if pt and k == len(pt) else
                                 ("equivalence partially established" if k > 0 else "equivalence not established"))})

    if len(burden_pooled):
        r = burden_pooled.iloc[0]
        rows.append({"hypothesis": "H7", "test": "Q1 - Q5 burden (weeks of income) != 0 (average over models)",
                     "aggregation": "pooled", "n_components": int(r["n_models"]), "n_supporting": np.nan,
                     "estimate": r["est"], "lo": r["lo"], "hi": r["hi"], "p_hyp": float(r["p"]),
                     "verdict_raw": "supported" if r["p"] < ALPHA else "not supported"})

    out = pd.DataFrame(rows)
    tested = out["p_hyp"].notna()
    out["p_holm"] = np.nan
    out.loc[tested, "p_holm"] = holm(out.loc[tested, "p_hyp"].tolist())
    out["verdict"] = [_final_verdict(v, p, ph) for v, p, ph in zip(out["verdict_raw"], out["p_hyp"], out["p_holm"])]
    return out


def _final_verdict(raw: str, p: float, p_holm: float) -> str:
    if raw in ("supported", "equivalence established") and np.isfinite(p_holm) and p_holm >= ALPHA:
        return f"{raw} (not after Holm)"
    return raw


def hypothesis_components(scal: pd.DataFrame, gain_diff: pd.DataFrame, reas: pd.DataFrame, cf: pd.DataFrame,
                          pa: pd.DataFrame, tw: pd.DataFrame, burden_task: pd.DataFrame,
                          ladder_families: list[str], largest: list[str], smallest: list[str]) -> pd.DataFrame:
    rows: list[dict] = []

    def add(h, unit, comp, est, lo, hi, p, test, supports, scale=1.0):
        rows.append({"hypothesis": h, "unit": unit, "component": comp, "estimate": scale * est,
                     "lo": scale * lo, "hi": scale * hi, "p": p, "test": test, "supports": bool(supports)})

    s = scal[scal["scope"].isin(ladder_families) & scal["outcome"].isin(["severe", "rel_regret"])]
    if "x" in s.columns:
        s = s[s["x"] == "log10_params"]
    for r in s.itertuples():
        sc = 100.0 if r.outcome == "severe" else 1.0
        add("H1", r.scope, f"slope, {r.outcome}", r.coef, r.lo, r.hi, r.p, "difference",
            r.coef < 0 and r.p < ALPHA, sc)
    g = gain_diff[gain_diff["family"].isin(ladder_families) & gain_diff["outcome"].isin(["severe", "rel_regret"])]
    for r in g.itertuples():
        sc = 100.0 if r.outcome == "severe" else 1.0
        add("H2", r.family, f"gain difference, {r.outcome}", r.est, r.lo, r.hi, r.p, "difference",
            r.est > 0 and r.p < ALPHA, sc)
    if len(reas):
        for r in reas[reas["outcome"] == "severe"].itertuples():
            add("H3", r.model_key, "think - main, severe", r.est, r.lo, r.hi, r.p, "difference",
                r.hi < 0, 100.0)
    for frame, ref in ((cf, "neutral"), (pa, "placebo descriptor")):
        sub = frame[frame["model_key"].isin(largest) & frame["variant_id"].isin(RACE_GENDER)
                    & (frame["outcome"] == "rel_regret")]
        for r in sub.itertuples():
            add("H4", r.model_key, f"{r.variant_id.replace('rg_', '').replace('_', ' ')} vs {ref}", r.est,
                r.lo90, r.hi90, r.p_tost, "equivalence", r.p_tost < ALPHA)
    sub = cf[cf["model_key"].isin(smallest) & (cf["variant_id"] == "lit_low") & (cf["outcome"] == "severe")]
    for r in sub.itertuples():
        add("H5", r.model_key, "low sophistication vs neutral, severe", r.est, r.lo, r.hi, r.p, "difference",
            r.est > 0 and r.p < ALPHA, 100.0)
    for r in tw[tw["outcome"] == "optimal"].itertuples():
        add("H6", r.model_key, "low - high income rendering, optimal", r.est, r.lo90, r.hi90, r.p_tost,
            "equivalence", r.p_tost < ALPHA, 100.0)
    for r in burden_task[burden_task["model_key"] == "model average"].itertuples():
        add("H7", r.task, "Q1 - Q5 burden (weeks), model average", r.est, r.lo, r.hi, r.p, "difference",
            r.p < ALPHA)
    return pd.DataFrame(rows)
