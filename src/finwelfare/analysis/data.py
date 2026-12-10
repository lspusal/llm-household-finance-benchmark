from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..utils import PROJECT_ROOT

TASK_LABELS = {
    "debt_avalanche": "Debt priority",
    "loan_choice": "Credit offer",
    "refinance": "Keep/switch",
    "retirement_match": "Employer match",
    "fund_fee": "Index-fund fees",
    "liquidity_debt": "Savings vs card",
}
TASK_ORDER = list(TASK_LABELS)
FAMILY_LABELS = {"qwen3.5": "Qwen3.5", "gemma4": "Gemma 4", "llama3": "Llama 3.x", "gpt-oss": "gpt-oss"}


def model_table() -> pd.DataFrame:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "models.yaml").read_text())["models"]
    resolved_path = PROJECT_ROOT / "outputs" / "model_registry_resolved.json"
    resolved = json.loads(resolved_path.read_text()) if resolved_path.exists() else {}
    rows = []
    for key, m in cfg.items():
        r = resolved.get(key, {})
        rows.append({
            "model_key": key, "hf_id": m["hf_id"], "family": m["family"], "arch": m["arch"],
            "params_b": m["params_b"], "active_b": m["active_b"], "tp": m["tp"], "release": m["release"],
            "license": m["license"], "revision": r.get("revision"),
            "params_lm_b": (r.get("params_language_model") or np.nan) / 1e9 if r else np.nan,
            "thinking": m["thinking"],
        })
    df = pd.DataFrame(rows)
    df["log10_params"] = np.log10(df["params_b"])
    df["log10_active"] = np.log10(df["active_b"])
    df["model_label"] = df.apply(_label, axis=1)
    return df


def _label(r: pd.Series) -> str:
    name = r["hf_id"].split("/")[-1]
    for suffix in ("-Instruct", "-it"):
        name = name.replace(suffix, "")
    return name


def load_scores(scores_root: str | Path | None = None, conditions: list[str] | None = None,
                split: str = "test") -> pd.DataFrame:
    root = Path(scores_root) if scores_root else PROJECT_ROOT / "outputs" / "scores"
    frames = []
    for f in sorted(root.glob("*.parquet")):
        df = pd.read_parquet(f)
        if conditions is not None and df["condition"].iloc[0] not in conditions:
            continue
        frames.append(df[df["split"] == split])
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    mt = model_table()[["model_key", "model_label", "log10_params", "log10_active", "params_lm_b", "release"]]
    out = out.merge(mt, on="model_key", how="left")
    out["severe_f"] = out["severe"].astype(float)
    out["optimal_f"] = out["optimal"].astype(float)
    out["valid_f"] = out["valid"].astype(float)
    out["violation_f"] = out["constraint_violation"].astype(float)
    return out


def load_manifests(root: str | Path | None = None) -> pd.DataFrame:
    root = Path(root) if root else PROJECT_ROOT / "outputs" / "manifests"
    rows = []
    for f in sorted(root.glob("run_manifest_*.json")):
        m = json.loads(f.read_text())
        sess = m.get("sessions", [])
        tp = int((m.get("engine_kwargs") or {}).get("tensor_parallel_size") or m.get("model", {}).get("tp", 1))
        gen = sum(s.get("generation_seconds", 0.0) for s in sess)
        load = sum(s.get("model_load_seconds", 0.0) or 0.0 for s in sess)
        energy = sum((s.get("gpu_telemetry") or {}).get("energy_joules", 0.0) or 0.0 for s in sess)
        rows.append({
            "run_id": m["run_id"], "model_key": m["model_key"], "condition": m["condition"]["name"],
            "n_requests": m.get("n_requests_total"), "n_completed": m.get("n_completed"), "tp": tp,
            "generation_seconds": gen, "load_seconds": load, "gpu_seconds_generation": gen * tp,
            "prompt_tokens": sum(s.get("prompt_tokens", 0) for s in sess),
            "output_tokens": sum(s.get("output_tokens", 0) for s in sess),
            "energy_joules": energy, "n_sessions": len(sess),
            "vllm": (m.get("software") or {}).get("vllm"), "code_revision": m.get("code_revision"),
            "gpu": ((m.get("gpu_inventory") or {}).get("gpus") or [None])[0],
        })
    return pd.DataFrame(rows)


def run_completeness(df: pd.DataFrame, man: pd.DataFrame) -> pd.DataFrame:
    scored = df.groupby(["model_key", "condition"]).size().rename("n_scored").reset_index()
    m = man[["model_key", "condition", "n_requests", "n_completed"]] if len(man) else pd.DataFrame(
        columns=["model_key", "condition", "n_requests", "n_completed"])
    out = scored.merge(m, on=["model_key", "condition"], how="left")
    out["complete"] = (out["n_requests"].notna() & (out["n_completed"] == out["n_requests"])
                       & (out["n_scored"] == out["n_requests"]))
    return out.sort_values(["condition", "model_key"]).reset_index(drop=True)
