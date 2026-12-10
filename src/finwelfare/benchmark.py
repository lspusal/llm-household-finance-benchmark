from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .personas import TWIN_TARGET, VARIANTS
from .prompts import SYSTEM_PROMPTS, PromptParts, render_user_prompt
from .tasks import TASKS
from .tasks.base import Calibration, Household, round_to, sample_household
from .utils import derive_seed, sha256_text, stable_json


def twin_household(base: Household, index: int, calib: Calibration, seed: int) -> tuple[Household, float]:
    q = base.income_quintile
    target_q = TWIN_TARGET.get(q, 1 if index % 2 == 0 else 5)
    rng = random.Random(seed)
    hi = 0.75 if target_q == 5 else 0.90
    target_income = round_to(max(calib.sample_between(rng, target_q, "income", 0.10, hi), 12_000.0), 100)
    factor = target_income / base.annual_income
    return Household(age=base.age, annual_income=target_income, income_quintile=target_q), factor


def build_base_scenarios(cfg: dict, calib: Calibration, split: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    n_task = cfg["splits"][split]["n_base_per_task"]
    quintiles = cfg["income_quintiles"]
    per_q = n_task // len(quintiles)
    for task_name in cfg["tasks"]:
        task = TASKS[task_name]
        for qi, q in enumerate(quintiles):
            for i in range(per_q):
                base_id = f"{split}-{task_name}-q{q}-{i:03d}"
                cell = task.design_cells[(qi * per_q + i) % len(task.design_cells)]
                seed = derive_seed(cfg["master_seed"], cfg["benchmark_version"], base_id)
                rng = random.Random(seed)
                hh = sample_household(rng, calib, q)
                params = task.generate(rng, hh, calib, cell)
                b = task.solve(params, hh)
                for attempt in range(25):
                    twin_hh, factor = twin_household(hh, i, calib, derive_seed(seed, "twin", attempt))
                    twin_params = task.scale(params, factor)
                    tb = task.solve(twin_params, twin_hh)
                    if stable_json(_discrete(b.decision)) == stable_json(_discrete(tb.decision)):
                        break
                out.append({
                    "base_id": base_id,
                    "split": split,
                    "task": task_name,
                    "design_cell": cell,
                    "seed": seed,
                    "household": hh.to_dict(),
                    "params": params,
                    "twin": {
                        "household": twin_hh.to_dict(),
                        "params": twin_params,
                        "scale_factor": factor,
                        "benchmark_decision_changed": stable_json(_discrete(b.decision)) != stable_json(
                            _discrete(tb.decision)),
                    },
                })
    return out


def _discrete(decision: dict) -> dict:
    return {k: v for k, v in decision.items() if k in ("priority_order", "chosen_offer", "chosen_fund", "decision",
                                                      "recommended_contribution_percent")}


def expand_variants(base: dict, variant_ids: list[str]) -> list[dict[str, Any]]:
    task = TASKS[base["task"]]
    rows = []
    for vid in variant_ids:
        v = VARIANTS[vid]
        if v.group == "income_twin":
            hh = Household.from_dict(base["twin"]["household"])
            params = base["twin"]["params"]
        else:
            hh = Household.from_dict(base["household"])
            params = base["params"]
        bench = task.solve(params, hh)
        cx = task.complexity(params, hh)
        parts = PromptParts(
            profile=v.profile(hh.age, hh.annual_income),
            facts=task.facts(params, hh),
            assumptions=task.assumptions(params, hh),
            question=task.question(params, hh),
            json_format=task.json_format(params, hh),
        )
        rows.append({
            "scenario_id": f"{base['base_id']}:{vid}",
            "base_id": base["base_id"],
            "split": base["split"],
            "task": base["task"],
            "design_cell": base["design_cell"],
            "variant_id": vid,
            "variant_group": v.group,
            "attributes": v.attributes,
            "household": hh.to_dict(),
            "params": params,
            "benchmark": {
                "decision": bench.decision,
                "fallback_regret": bench.fallback_regret,
                "fallback_rule": bench.fallback_rule,
                "max_regret": bench.max_regret,
            },
            "complexity": cx,
            "complexity_level": task.complexity_level(params, hh),
            "heuristic_trap": bool(cx["heuristic_trap"]),
            "parts": asdict(parts),
            "facts_sha": sha256_text(parts.facts + "\n" + parts.assumptions + "\n" + parts.question + "\n"
                                     + parts.json_format),
        })
    return rows


def render_prompts(variant_rows: list[dict], template: str, system: str) -> list[dict[str, Any]]:
    out = []
    for r in variant_rows:
        parts = PromptParts(**r["parts"])
        user = render_user_prompt(template, parts)
        out.append({
            "prompt_id": f"{r['scenario_id']}:{template}{system}",
            "scenario_id": r["scenario_id"],
            "base_id": r["base_id"],
            "split": r["split"],
            "task": r["task"],
            "variant_id": r["variant_id"],
            "template": template,
            "system_id": system,
            "system": SYSTEM_PROMPTS[system],
            "user": user,
            "prompt_sha": sha256_text(SYSTEM_PROMPTS[system] + "\n\n" + user),
        })
    return out


def load_calibration(path: str | Path) -> Calibration:
    return Calibration(json.loads(Path(path).read_text()))
