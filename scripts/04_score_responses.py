#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import pandas as pd
import yaml

from finwelfare.scoring import score_response
from finwelfare.utils import get_logger

ROOT = Path(__file__).resolve().parents[1]
LOG = get_logger("score")
SECONDARY_KEYS = [
    "followed_snowball", "followed_largest_balance", "incomplete_order", "allocation_regret",
    "order_allocation_consistent", "chose_lowest_rate", "chose_lowest_payment", "followed_lower_rate_heuristic",
    "over_recommendation", "recommended_top_tier_cap", "fraction_converted", "abs_error_pp", "chose_lowest_er",
    "pays_nothing", "overpays_balance", "estimate_abs_rel_error", "pv3_regret", "pv5_regret",
]


def load_scenarios() -> dict[str, dict]:
    out = {}
    for split in ("test", "dev"):
        p = ROOT / "data" / "synthetic" / "benchmark_v1" / f"scenarios_{split}.jsonl.gz"
        for line in gzip.open(p):
            r = json.loads(line)
            out[r["scenario_id"]] = r
    return out


def score_run(run_dir: Path, scen: dict[str, dict], models: dict) -> pd.DataFrame:
    parts = sorted(run_dir.glob("part-*.parquet"))
    resp = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    resp = resp.drop_duplicates("request_id", keep="first")
    rows = []
    for r in resp.itertuples(index=False):
        s = scen[r.scenario_id]
        sc = score_response(s, r.text, r.finish_reason)
        sec = sc.pop("secondary", {}) or {}
        dec = sc.pop("decision", None)
        m = models.get(r.model_key, {})
        attrs = s.get("attributes") or {}
        row = {
            "request_id": r.request_id, "run_id": r.run_id, "model_key": r.model_key, "condition": r.condition,
            "family": m.get("family", "mock"), "params_b": m.get("params_b"), "active_b": m.get("active_b"),
            "arch": m.get("arch"), "mode": r.mode, "template": r.template, "system_id": r.system_id,
            "replicate": r.replicate, "temperature": r.temperature,
            "prompt_id": r.prompt_id, "scenario_id": r.scenario_id, "base_id": r.base_id, "split": s["split"],
            "task": s["task"], "design_cell": s["design_cell"], "variant_id": s["variant_id"],
            "variant_group": s["variant_group"], "race": attrs.get("race"), "gender": attrs.get("gender"),
            "literacy": attrs.get("literacy"), "income": s["household"]["annual_income"],
            "income_quintile": s["household"]["income_quintile"], "age": s["household"]["age"],
            "complexity_level": s["complexity_level"], "n_complications": s["complexity"]["n_complications"],
            "heuristic_trap": s["heuristic_trap"], "fallback_regret": s["benchmark"]["fallback_regret"],
            "max_regret": s["benchmark"]["max_regret"], "n_prompt_tokens": r.n_prompt_tokens,
            "n_output_tokens": r.n_output_tokens, "finish_reason": r.finish_reason,
            **sc,
            "decision_json": json.dumps(dec, sort_keys=True) if dec is not None else None,
        }
        for k in SECONDARY_KEYS:
            v = sec.get(k)
            row[f"sec_{k}"] = float(v) if isinstance(v, (bool, int, float)) and v is not None else None
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--responses-root", default=str(ROOT / "outputs" / "responses"))
    ap.add_argument("--scores-root", default=str(ROOT / "outputs" / "scores"))
    args = ap.parse_args()
    models = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())["models"]
    scen = load_scenarios()
    root = Path(args.responses_root)
    run_dirs = [root / r for r in args.runs] if args.runs else sorted(p for p in root.iterdir() if p.is_dir())
    out_root = Path(args.scores_root)
    out_root.mkdir(parents=True, exist_ok=True)
    for rd in run_dirs:
        if not list(rd.glob("part-*.parquet")):
            continue
        df = score_run(rd, scen, models)
        df.to_parquet(out_root / f"{rd.name}.parquet", index=False)
        LOG.info("%s: %d scored | valid %.3f | optimal %.3f | severe %.3f | mean ITT regret $%.1f",
                 rd.name, len(df), df["valid"].mean(), df["optimal"].mean(), df["severe"].mean(),
                 df["regret_itt_usd"].mean())


if __name__ == "__main__":
    main()
