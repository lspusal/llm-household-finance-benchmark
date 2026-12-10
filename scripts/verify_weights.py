#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check(item: tuple[str, str, str]) -> dict:
    key, name, target = item
    blob = os.path.basename(target)
    ok = None
    digest = None
    if re.fullmatch(r"[0-9a-f]{64}", blob):
        digest = sha256(target)
        ok = digest == blob
    return {"model": key, "file": name, "blob": blob, "sha256": digest, "match": ok}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    reg = json.loads((ROOT / "outputs" / "model_registry_resolved.json").read_text())
    items, modified = [], []
    for key, v in sorted(reg.items()):
        snap = Path(v["snapshot_path"])
        for f in sorted(snap.iterdir()):
            if f.name.endswith(".safetensors"):
                items.append((key, f.name, os.path.realpath(f)))
            elif f.is_file() and not f.is_symlink() and "models/" not in str(snap).replace(str(ROOT), ""):
                modified.append({"model": key, "file": f.name})
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(check, items, chunksize=1))
    bad = [r for r in results if r["match"] is False]
    out = {"n_files": len(results), "n_verified": sum(r["match"] is True for r in results), "n_mismatch": len(bad),
           "mismatches": bad, "regular_files_in_shared_snapshots": modified, "files": results}
    (ROOT / "outputs" / "weights_integrity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_files", "n_verified", "n_mismatch", "regular_files_in_shared_snapshots")}))


if __name__ == "__main__":
    main()
