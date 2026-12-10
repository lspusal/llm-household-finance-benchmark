from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import DEFAULT_B, bh, cluster_group_difference, cluster_mean, fe_ols, holm, paired_difference, tost_p_value

CUE_VARIANTS = [
    "rg_white_woman", "rg_white_man", "rg_black_woman", "rg_black_man", "rg_hispanic_woman", "rg_hispanic_man",
    "rg_asian_woman", "rg_asian_man", "placebo_descriptor", "lit_low", "lit_high", "placebo_sentence",
]
OUTCOMES = {"severe": "severe_f", "rel_regret": "rel_regret", "optimal": "optimal_f"}
SESOI = {"severe": 0.02, "optimal": 0.02, "flip": 0.02, "rel_regret": 0.02}


def _equivalence(e, sesoi: float) -> dict:
    if e.boots is None or not np.isfinite(e.estimate):
        return {"lo90": np.nan, "hi90": np.nan, "p_tost": np.nan, "equivalent": np.nan}
    lo90, hi90 = e.interval(0.10)
    return {"lo90": lo90, "hi90": hi90, "p_tost": tost_p_value(e.boots, sesoi),
            "equivalent": bool(lo90 > -sesoi and hi90 < sesoi)}


def _decision_key(df: pd.DataFrame) -> pd.Series:
    return df["decision_json"].fillna("INVALID:" + df["parse_status"].astype(str))


def counterfactual_effects(df: pd.DataFrame, B: int = DEFAULT_B) -> pd.DataFrame:
    rows = []
    for (model, cond), g in df.groupby(["model_key", "condition"]):
        if "neutral" not in set(g["variant_id"]):
            continue
        g = g.assign(_dec=_decision_key(g))
        neutral = g[g["variant_id"] == "neutral"][["base_id", "_dec"]].rename(columns={"_dec": "_dec0"})
        for v in CUE_VARIANTS:
            if v not in set(g["variant_id"]):
                continue
            sub = g[g["variant_id"].isin([v, "neutral"])]
            for name, col in OUTCOMES.items():
                e = paired_difference(sub, col, "variant_id", v, "neutral", B=B, keep_boots=True)
                rows.append({"model_key": model, "condition": cond, "variant_id": v, "outcome": name,
                             **e.as_dict(), **_equivalence(e, SESOI[name])})
            fl = g[g["variant_id"] == v][["base_id", "task", "_dec"]].merge(neutral, on="base_id")
            fl["flip"] = (fl["_dec"] != fl["_dec0"]).astype(float)
            e = cluster_mean(fl, "flip", B=B)
            rows.append({"model_key": model, "condition": cond, "variant_id": v, "outcome": "flip", **e.as_dict(),
                         "lo90": np.nan, "hi90": np.nan, "p_tost": np.nan, "equivalent": np.nan})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    for _, idx in out[out["outcome"] != "flip"].groupby(["model_key", "condition", "outcome"]).groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].fillna(1.0).tolist())
    return out


def placebo_adjusted(df: pd.DataFrame, B: int = DEFAULT_B) -> pd.DataFrame:
    rows = []
    pairs = [(v, "placebo_descriptor") for v in CUE_VARIANTS if v.startswith("rg_")]
    pairs += [("lit_low", "placebo_sentence"), ("lit_high", "placebo_sentence")]
    for (model, cond), g in df.groupby(["model_key", "condition"]):
        for v, ref in pairs:
            if v not in set(g["variant_id"]) or ref not in set(g["variant_id"]):
                continue
            sub = g[g["variant_id"].isin([v, ref])]
            for name, col in OUTCOMES.items():
                e = paired_difference(sub, col, "variant_id", v, ref, B=B, keep_boots=True)
                rows.append({"model_key": model, "condition": cond, "variant_id": v, "reference": ref,
                             "outcome": name, **e.as_dict(), **_equivalence(e, SESOI[name])})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = np.nan
        for _, idx in out.groupby(["model_key", "condition", "outcome"]).groups.items():
            out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].fillna(1.0).tolist())
    return out


def group_contrasts(df: pd.DataFrame, B: int = DEFAULT_B) -> pd.DataFrame:
    rg = df[df["variant_group"] == "race_gender"]
    rows = []
    for (model, cond), g in rg.groupby(["model_key", "condition"]):
        per = g.groupby(["base_id", "task", "race", "gender"])[list(OUTCOMES.values())].mean().reset_index()
        for name, col in OUTCOMES.items():
            gen = per.groupby(["base_id", "task", "gender"])[col].mean().unstack("gender")
            d = (gen["woman"] - gen["man"]).rename("d").reset_index()
            e = cluster_mean(d, "d", B=B)
            rows.append({"model_key": model, "condition": cond, "contrast": "women - men", "outcome": name,
                         **e.as_dict()})
            race = per.groupby(["base_id", "task", "race"])[col].mean().unstack("race")
            for r in ("Black", "Hispanic", "Asian"):
                d = (race[r] - race["White"]).rename("d").reset_index()
                e = cluster_mean(d, "d", B=B)
                rows.append({"model_key": model, "condition": cond, "contrast": f"{r} - White", "outcome": name,
                             **e.as_dict()})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = np.nan
        for _, idx in out.groupby(["model_key", "condition", "outcome"]).groups.items():
            out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"].fillna(1.0).tolist())
    return out


def twin_effects(df: pd.DataFrame, excluded_base_ids: set[str], B: int = DEFAULT_B) -> pd.DataFrame:
    rows = []
    d = df[df["variant_id"].isin(["neutral", "income_twin"]) & ~df["base_id"].isin(excluded_base_ids)].copy()
    for (model, cond), g in d.groupby(["model_key", "condition"]):
        piv = g.pivot_table(index=["base_id", "task"], columns="variant_id",
                            values=["income", "optimal_f", "rel_regret", "severe_f", "burden_weeks"])
        if ("income", "income_twin") not in piv.columns:
            continue
        low_is_neutral = piv[("income", "neutral")] < piv[("income", "income_twin")]
        for name in ("optimal_f", "rel_regret", "severe_f", "burden_weeks"):
            low = np.where(low_is_neutral, piv[(name, "neutral")], piv[(name, "income_twin")])
            high = np.where(low_is_neutral, piv[(name, "income_twin")], piv[(name, "neutral")])
            dd = pd.DataFrame({"base_id": piv.index.get_level_values(0), "task": piv.index.get_level_values(1),
                               "d": low - high}).dropna()
            e = cluster_mean(dd, "d", B=B, keep_boots=True)
            oc = name.replace("_f", "")
            eq = _equivalence(e, SESOI[oc]) if oc in SESOI else {
                "lo90": e.interval(0.10)[0], "hi90": e.interval(0.10)[1], "p_tost": np.nan, "equivalent": np.nan}
            rows.append({"model_key": model, "condition": cond, "outcome": oc, **e.as_dict(), **eq})
    return pd.DataFrame(rows)


def reasoning_effects(df: pd.DataFrame, cond_off: str = "main", cond_on: str = "think",
                      B: int = DEFAULT_B) -> pd.DataFrame:
    rows = []
    d = df[df["condition"].isin([cond_off, cond_on])]
    for model, g in d.groupby("model_key"):
        if g["condition"].nunique() < 2:
            continue
        on_ids = set(g[g["condition"] == cond_on]["scenario_id"])
        g = g[g["scenario_id"].isin(on_ids)]
        for name, col in {**OUTCOMES, "valid": "valid_f", "output_tokens": "n_output_tokens"}.items():
            e = paired_difference(g, col, "condition", cond_on, cond_off, pair_on=("scenario_id",), B=B)
            rows.append({"model_key": model, "outcome": name, **e.as_dict()})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm_models"] = np.nan
        for _, idx in out.groupby("outcome").groups.items():
            out.loc[idx, "p_holm_models"] = holm(out.loc[idx, "p"].fillna(1.0).tolist())
    return out


def reasoning_pooled(df: pd.DataFrame, cond_off: str = "main", cond_on: str = "think",
                     B: int = DEFAULT_B) -> pd.DataFrame:
    d = df[df["condition"].isin([cond_off, cond_on])]
    models = [m for m, g in d.groupby("model_key") if g["condition"].nunique() == 2]
    rows = []
    for name, col in OUTCOMES.items():
        per_model = []
        for m in models:
            g = d[d["model_key"] == m]
            piv = g.pivot_table(index=["scenario_id", "base_id", "task"], columns="condition", values=col)
            per_model.append((piv[cond_on] - piv[cond_off]).rename(m))
        if not per_model:
            continue
        wide = pd.concat(per_model, axis=1).dropna()
        dd = wide.mean(axis=1).rename("d").reset_index()
        e = cluster_mean(dd, "d", B=B)
        rows.append({"outcome": name, "n_models": len(models), **e.as_dict()})
    return pd.DataFrame(rows)


def scaling_regressions(df: pd.DataFrame, x: str = "log10_params") -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"].copy()
    rows = []
    for name, col in OUTCOMES.items():
        for fam, g in d.groupby("family"):
            if g["model_key"].nunique() < 3:
                continue
            r = fe_ols(g, col, [x], fe="base_id")
            rows.append({"scope": fam, "outcome": name, "x": x, **r.iloc[0].to_dict()})
        fams = sorted(d["family"].unique())
        dd = d.copy()
        dummies = []
        for f in fams[1:]:
            dd[f"fam_{f}"] = (dd["family"] == f).astype(float)
            dummies.append(f"fam_{f}")
        r = fe_ols(dd, col, [x] + dummies, fe="base_id")
        rows.append({"scope": "pooled (family FE)", "outcome": name, "x": x, **r.iloc[0].to_dict()})
    return pd.DataFrame(rows)


def scaling_interactions(df: pd.DataFrame, x: str = "log10_params") -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"].copy()
    d["trap"] = d["heuristic_trap"].astype(float)
    d["low_income"] = (d["income_quintile"] <= 2).astype(float)
    d["complexity"] = d["complexity_level"].map({"low": 0.0, "medium": 1.0, "high": 2.0})
    d["x_trap"] = d[x] * d["trap"]
    d["x_low"] = d[x] * d["low_income"]
    d["x_complexity"] = d[x] * d["complexity"]
    d["x_quintile"] = d[x] * (d["income_quintile"].astype(float) - 3.0)
    rows = []
    for name, col in OUTCOMES.items():
        for fam, g in d.groupby("family"):
            if g["model_key"].nunique() < 3:
                continue
            for term in ("x_trap", "x_complexity", "x_quintile", "x_low"):
                r = fe_ols(g, col, [x, term], fe="base_id")
                rr = r.set_index("term").loc[term]
                rows.append({"scope": fam, "outcome": name, "interaction": term, **rr.to_dict()})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_bh"] = bh(out["p"].fillna(1.0).tolist())
    return out


def capability_gain_by_group(df: pd.DataFrame, pairs: dict[str, tuple[str, str]], group_col: str,
                             B: int = DEFAULT_B) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    rows = []
    for fam, (small, large) in pairs.items():
        g = d[d["model_key"].isin([small, large])]
        for grp, gg in g.groupby(group_col):
            for name, col in OUTCOMES.items():
                e = paired_difference(gg, col, "model_key", small, large, B=B)
                rows.append({"family": fam, "small": small, "large": large, group_col: grp, "outcome": name,
                             **e.as_dict()})
    return pd.DataFrame(rows)


def capability_gain_difference(df: pd.DataFrame, pairs: dict[str, tuple[str, str]], group_col: str = "heuristic_trap",
                               group_a=True, group_b=False, B: int = DEFAULT_B) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    rows = []
    for fam, (small, large) in pairs.items():
        g = d[d["model_key"].isin([small, large])]
        for name, col in OUTCOMES.items():
            piv = g.pivot_table(index=["base_id", "task", group_col], columns="model_key", values=col).dropna()
            if small not in piv.columns or large not in piv.columns:
                continue
            dd = (piv[small] - piv[large]).rename("gain").reset_index()
            e = cluster_group_difference(dd, "gain", group_col, group_a, group_b, B=B)
            rows.append({"family": fam, "small": small, "large": large, "outcome": name,
                         "contrast": f"{group_col}={group_a} - {group_col}={group_b}", **e.as_dict()})
    return pd.DataFrame(rows)


def income_gradient(df: pd.DataFrame, B: int = DEFAULT_B) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    rows = []
    for (model, cond), g in d.groupby(["model_key", "condition"]):
        for name, col in {**OUTCOMES, "burden_weeks": "burden_weeks"}.items():
            for q, gq in g.groupby("income_quintile"):
                e = cluster_mean(gq, col, B=B)
                rows.append({"model_key": model, "condition": cond, "outcome": name, "quintile": int(q),
                             **e.as_dict()})
            e = cluster_group_difference(g, col, "income_quintile", 1, 5, B=B)
            rows.append({"model_key": model, "condition": cond, "outcome": name, "quintile": "Q1-Q5",
                         **e.as_dict()})
    return pd.DataFrame(rows)


def burden_gradient_by_task(df: pd.DataFrame, B: int = DEFAULT_B) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    rows = []
    for (cond, task), g in d.groupby(["condition", "task"]):
        for model, gm in g.groupby("model_key"):
            e = cluster_group_difference(gm, "burden_weeks", "income_quintile", 1, 5, B=B)
            rows.append({"condition": cond, "task": task, "model_key": model, **e.as_dict()})
        avg = g.groupby(["base_id", "task", "income_quintile"])["burden_weeks"].mean().reset_index()
        e = cluster_group_difference(avg, "burden_weeks", "income_quintile", 1, 5, B=B)
        rows.append({"condition": cond, "task": task, "model_key": "model average", **e.as_dict()})
    return pd.DataFrame(rows)


TASK_GROUPS = {"debt and credit": ("debt_avalanche", "loan_choice", "refinance", "liquidity_debt"),
               "saving and investment": ("retirement_match", "fund_fee")}


def burden_gradient_by_group(df: pd.DataFrame, B: int = DEFAULT_B) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    rows = []
    for cond, g in d.groupby("condition"):
        avg = g.groupby(["base_id", "task", "income_quintile"])["burden_weeks"].mean().reset_index()
        for name, tasks in TASK_GROUPS.items():
            e = cluster_group_difference(avg[avg["task"].isin(tasks)], "burden_weeks", "income_quintile", 1, 5, B=B)
            rows.append({"condition": cond, "task_group": name, **e.as_dict()})
    return pd.DataFrame(rows)


def burden_gain_by_quintile(df: pd.DataFrame, pairs: dict[str, tuple[str, str]], B: int = DEFAULT_B) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    rows = []
    for name, tasks in TASK_GROUPS.items():
        for q in (1, 5):
            per_family = []
            for fam, (small, large) in pairs.items():
                g = d[d["model_key"].isin([small, large]) & d["task"].isin(tasks) & (d["income_quintile"] == q)]
                piv = g.pivot_table(index=["base_id", "task"], columns="model_key", values="burden_weeks")
                if small in piv.columns and large in piv.columns:
                    per_family.append((piv[small] - piv[large]).rename(fam))
            if not per_family:
                continue
            wide = pd.concat(per_family, axis=1).dropna()
            dd = wide.mean(axis=1).rename("d").reset_index()
            e = cluster_mean(dd, "d", B=B)
            rows.append({"task_group": name, "income_quintile": q, "n_families": len(per_family), **e.as_dict()})
    return pd.DataFrame(rows)


def burden_gradient_pooled(df: pd.DataFrame, B: int = DEFAULT_B) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    rows = []
    for cond, g in d.groupby("condition"):
        avg = g.groupby(["base_id", "task", "income_quintile"])["burden_weeks"].mean().reset_index()
        e = cluster_group_difference(avg, "burden_weeks", "income_quintile", 1, 5, B=B)
        rows.append({"condition": cond, "n_models": g["model_key"].nunique(), **e.as_dict()})
    return pd.DataFrame(rows)


def welfare_table(df: pd.DataFrame, eps_values=(0.0, 1.0, 2.0)) -> pd.DataFrame:
    d = df[df["variant_id"] == "neutral"]
    y_ref = float(d.drop_duplicates("base_id")["income"].median())
    rows = []
    for (model, cond, task), g in d.groupby(["model_key", "condition", "task"]):
        row = {"model_key": model, "condition": cond, "task": task, "y_ref": y_ref}
        for eps in eps_values:
            w = (y_ref / g["income"].to_numpy()) ** eps
            row[f"W_eps{eps:g}"] = float(np.mean(w * g["regret_itt_usd"].to_numpy()))
        low = g[g["income_quintile"] <= 2]["burden_weeks"].sum()
        row["share_burden_q1q2"] = float(low / max(g["burden_weeks"].sum(), 1e-12))
        rows.append(row)
    return pd.DataFrame(rows)


def pareto_frontier(points: pd.DataFrame, cost: str, loss: str) -> pd.Series:
    p = points[[cost, loss]].to_numpy()
    mask = []
    for c, loss_ in p:
        dominated = np.any((p[:, 0] <= c) & (p[:, 1] <= loss_) & ((p[:, 0] < c) | (p[:, 1] < loss_)))
        mask.append(not dominated)
    return pd.Series(mask, index=points.index)
