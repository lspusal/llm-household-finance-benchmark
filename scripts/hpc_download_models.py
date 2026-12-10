#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "model_registry_resolved.json"


def safetensors_param_counts(snapshot: Path) -> dict:
    cfg = json.loads((snapshot / "config.json").read_text())
    qcfg = cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config") or {}
    gptq_bits = int(qcfg.get("bits", 4)) if qcfg.get("quant_method") in ("gptq", "awq") else 4
    total = 0
    vision = 0
    expert = 0
    per_dtype: dict[str, int] = {}
    for f in sorted(snapshot.glob("*.safetensors")):
        with f.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            numel = 1
            for d in meta["shape"]:
                numel *= d
            dtype = meta["dtype"]
            if dtype in ("U8", "I8") and ("blocks" in name):
                numel *= 2
            if "scales" in name and dtype in ("U8",):
                continue
            if name.endswith((".qzeros", ".scales", ".g_idx")):
                continue
            if name.endswith(".qweight") and dtype == "I32":
                numel *= 32 // gptq_bits
            total += numel
            per_dtype[dtype] = per_dtype.get(dtype, 0) + numel
            low = name.lower()
            if re.search(r"(visual|vision|audio|mm_projector|multi_modal|embed_vision|embed_audio)", low):
                vision += numel
            elif re.search(r"experts\.", low) and "shared_expert" not in low:
                expert += numel
    return {"total": total, "non_language": vision, "language_model": total - vision, "routed_expert": expert,
            "by_dtype": per_dtype}


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--resolve-only", action="store_true", help="do not download; resolve local snapshots")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    cfg = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
    registry = json.loads(OUT.read_text()) if OUT.exists() else {}
    api = HfApi()
    for key in args.models:
        m = cfg["models"][key]
        t0 = time.time()
        if args.resolve_only:
            rev = registry.get(key, {}).get("revision")
            path = snapshot_download(m["hf_id"], revision=rev, local_files_only=True)
            sha = Path(path).name
        else:
            info = api.model_info(m["hf_id"])
            sha = info.sha
            path = snapshot_download(m["hf_id"], revision=sha, allow_patterns=cfg["download"]["allow_patterns"],
                                     ignore_patterns=cfg["download"]["ignore_patterns"], max_workers=8)
        snap = Path(path)
        cfgj = json.loads((snap / "config.json").read_text())
        counts = safetensors_param_counts(snap)
        text_cfg = cfgj.get("text_config", cfgj)
        n_exp = text_cfg.get("num_experts") or text_cfg.get("num_local_experts") or text_cfg.get("n_routed_experts")
        k_exp = text_cfg.get("num_experts_per_tok") or text_cfg.get("experts_per_token") or text_cfg.get("top_k_experts")
        if n_exp and k_exp and counts["routed_expert"] > 0:
            active = counts["language_model"] - counts["routed_expert"] + counts["routed_expert"] * k_exp / n_exp
        else:
            active = counts["language_model"]
        hashed = {}
        for fn in ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json",
                   "chat_template.jinja", "chat_template.json", "special_tokens_map.json"):
            if (snap / fn).exists():
                hashed[fn] = file_sha256(snap / fn)
        size = sum(f.stat().st_size for f in snap.glob("*") if f.is_file() or f.is_symlink())
        registry[key] = {
            "hf_id": m["hf_id"],
            "revision": sha,
            "snapshot_path": str(snap),
            "architectures": cfgj.get("architectures"),
            "torch_dtype": cfgj.get("torch_dtype") or text_cfg.get("torch_dtype"),
            "params_total": counts["total"],
            "params_language_model": counts["language_model"],
            "params_non_language": counts["non_language"],
            "params_active_estimate": int(active),
            "n_experts": n_exp,
            "experts_per_token": k_exp,
            "params_by_dtype": counts["by_dtype"],
            "file_sha256": hashed,
            "snapshot_bytes": size,
            "resolved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "download_seconds": round(time.time() - t0, 1),
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(registry, indent=2, sort_keys=True) + "\n")
        print(f"[ok] {key} {m['hf_id']}@{sha[:12]} LM params={counts['language_model']/1e9:.3f}B "
              f"active~{active/1e9:.3f}B ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    main()
