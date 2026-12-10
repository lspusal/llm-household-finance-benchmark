#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import yaml

from finwelfare.utils import sha256_file

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "finwelfare-research/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        fh.write(resp.read())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if file exists")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "data_sources.yaml").read_text())
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "SOURCES_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for src in cfg["sources"]:
        dest = RAW / src["filename"]
        if dest.exists() and not args.force and src["id"] in manifest:
            print(f"[skip] {src['id']} already downloaded")
            continue
        print(f"[get ] {src['id']} <- {src['url']}")
        download(src["url"], dest)
        manifest[src["id"]] = {
            "url": src["url"],
            "filename": src["filename"],
            "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "terms": src["terms"].strip(),
            "citation": src["citation"].strip(),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {manifest_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
