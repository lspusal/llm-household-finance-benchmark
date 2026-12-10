#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

from finwelfare.benchmark import build_base_scenarios, expand_variants, load_calibration, render_prompts
from finwelfare.prompts import all_prompt_hashes
from finwelfare.utils import git_commit, sha256_file, utc_now

ROOT = Path(__file__).resolve().parents[1]


def gz_bytes(rows: list[dict]) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as gz:
        for r in rows:
            gz.write((json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
    return buf.getvalue()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/benchmark_v1.yaml")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    cfg_path = ROOT / args.config
    cfg = yaml.safe_load(cfg_path.read_text())
    calib_path = ROOT / cfg["calibration_file"]
    calib = load_calibration(calib_path)
    out_dir = ROOT / cfg["output_dir"]

    files: dict[str, bytes] = {}
    counts: dict[str, dict] = {}
    for split in cfg["splits"]:
        bases = build_base_scenarios(cfg, calib, split)
        variants = [row for b in bases for row in expand_variants(b, cfg["variants"])]
        files[f"base_{split}.jsonl.gz"] = gz_bytes(bases)
        files[f"scenarios_{split}.jsonl.gz"] = gz_bytes(variants)
        for ps in cfg["prompt_sets"]:
            prompts = render_prompts(variants, ps["template"], ps["system"])
            files[f"prompts/{split}_{ps['template']}{ps['system']}.jsonl.gz"] = gz_bytes(prompts)
        counts[split] = {
            "n_base": len(bases),
            "n_variants": len(variants),
            "base_by_task": dict(Counter(b["task"] for b in bases)),
            "base_by_cell": dict(Counter(f"{b['task']}:{b['design_cell']}" for b in bases)),
            "twin_benchmark_changed": sum(b["twin"]["benchmark_decision_changed"] for b in bases),
        }

    digests = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    if args.check:
        manifest = json.loads((out_dir / "MANIFEST.json").read_text())
        bad = {k: (v, manifest["files"].get(k)) for k, v in digests.items() if manifest["files"].get(k) != v}
        if bad:
            print("CHECKSUM MISMATCH:", json.dumps(bad, indent=1))
            sys.exit(1)
        print(f"OK: {len(digests)} files reproduce the frozen checksums exactly.")
        return

    for name, data in files.items():
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    manifest = {
        "benchmark_version": cfg["benchmark_version"],
        "created_utc": utc_now(),
        "generator_git_commit": git_commit(),
        "config_file": args.config,
        "config_sha256": sha256_file(cfg_path),
        "calibration_file": cfg["calibration_file"],
        "calibration_sha256": sha256_file(calib_path),
        "prompt_hashes": all_prompt_hashes(),
        "counts": counts,
        "files": digests,
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(counts, indent=1))
    print(f"Wrote {len(files)} files + MANIFEST.json to {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
