from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ..prompts import all_prompt_hashes
from ..utils import PROJECT_ROOT, derive_seed, get_logger, sha256_file, stable_hash, utc_now
from .calculator import PROTOCOLS, protocol_hashes, run_two_round
from .conditions import Condition, chat_template_kwargs, load_conditions

LOG = get_logger("finwelfare.inference")
BENCH_DIR = PROJECT_ROOT / "data" / "synthetic" / "benchmark_v1"


def subset_base_ids(name: str | None, base_ids: list[str]) -> set[str]:
    if name is None:
        return set(base_ids)
    if name.startswith("stoch"):
        frac = int(name[5:]) / 100.0
        groups: dict[str, list[str]] = defaultdict(list)
        for b in base_ids:
            groups[b.rsplit("-", 1)[0]].append(b)
        keep: set[str] = set()
        for _g, ids in groups.items():
            ids = sorted(ids, key=lambda x: derive_seed("subset", name, x))
            keep.update(ids[: max(1, round(len(ids) * frac))])
        return keep
    raise ValueError(f"unknown subset {name}")


def load_requests(cond: Condition, model_key: str) -> list[dict[str, Any]]:
    path = BENCH_DIR / "prompts" / f"{cond.prompt_set}.jsonl.gz"
    rows = [json.loads(line) for line in gzip.open(path)]
    if cond.variants is not None:
        rows = [r for r in rows if r["variant_id"] in cond.variants]
    if cond.tasks is not None:
        rows = [r for r in rows if r["task"] in cond.tasks]
    keep = subset_base_ids(cond.subset, sorted({r["base_id"] for r in rows}))
    rows = [r for r in rows if r["base_id"] in keep]
    rows.sort(key=lambda r: r["prompt_id"])
    if cond.limit is not None:
        rows = rows[: cond.limit]
    reqs = []
    for r in rows:
        for rep in range(cond.replicates):
            seed = derive_seed("generation", r["prompt_id"], cond.mode, rep)
            rid = stable_hash({"m": model_key, "c": cond.name, "p": r["prompt_id"], "rep": rep})
            reqs.append({**r, "replicate": rep, "seed": seed, "request_id": rid})
    return reqs


class GpuTelemetry:

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples: list[dict[str, float]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = False
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
            self.available = True
        except Exception as exc:
            LOG.warning("NVML unavailable: %s", exc)
            self.handles = []

    def _run(self) -> None:
        nv = self._nvml
        while not self._stop.is_set():
            t = time.time()
            for i, h in enumerate(self.handles):
                try:
                    self.samples.append({
                        "t": t, "gpu": i,
                        "power_w": nv.nvmlDeviceGetPowerUsage(h) / 1000.0,
                        "util_pct": float(nv.nvmlDeviceGetUtilizationRates(h).gpu),
                        "mem_gib": nv.nvmlDeviceGetMemoryInfo(h).used / 2**30,
                    })
                except Exception:
                    pass
            self._stop.wait(self.interval)

    def start(self) -> None:
        if self.available:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> dict[str, Any]:
        if not self.available:
            return {"available": False}
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if not self.samples:
            return {"available": True, "n_samples": 0}
        df = pd.DataFrame(self.samples)
        energy = 0.0
        for _, g in df.groupby("gpu"):
            g = g.sort_values("t")
            dt = g["t"].diff().fillna(self.interval).clip(upper=5 * self.interval)
            energy += float((g["power_w"] * dt).sum())
        return {
            "available": True, "n_samples": int(len(df)), "n_gpus_sampled": int(df["gpu"].nunique()),
            "energy_joules": energy, "mean_power_w_per_gpu": float(df["power_w"].mean()),
            "mean_util_pct": float(df["util_pct"].mean()), "peak_mem_gib": float(df["mem_gib"].max()),
        }


def software_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for mod in ("vllm", "torch", "transformers", "tokenizers", "pandas", "pyarrow", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    try:
        import torch

        out["torch_cuda"] = torch.version.cuda
    except Exception:
        pass
    return out


def gpu_inventory() -> dict[str, Any]:
    try:
        q = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,uuid", "--format=csv,noheader"],
            text=True, timeout=30)
        rows = [r.strip() for r in q.strip().splitlines()]
        return {"n_gpus": len(rows), "gpus": rows}
    except Exception as exc:
        return {"n_gpus": 0, "error": str(exc)}


def code_revision() -> str | None:
    rev_file = PROJECT_ROOT / "REVISION"
    if rev_file.exists():
        return rev_file.read_text().strip()
    from ..utils import git_commit

    return git_commit()


def done_request_ids(out_dir: Path) -> set[str]:
    done: set[str] = set()
    for f in sorted(out_dir.glob("part-*.parquet")):
        done.update(pd.read_parquet(f, columns=["request_id"])["request_id"].tolist())
    return done


def next_part_index(out_dir: Path) -> int:
    parts = sorted(out_dir.glob("part-*.parquet"))
    return 0 if not parts else int(parts[-1].stem.split("-")[1]) + 1


def write_shard(out_dir: Path, rows: list[dict]) -> Path:
    idx = next_part_index(out_dir)
    path = out_dir / f"part-{idx:05d}.parquet"
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    os.replace(tmp, path)
    return path


class MockBackend:

    name = "mock"

    def __init__(self, model_key: str):
        from ..tasks import TASKS

        self.tasks = TASKS
        self.model_key = model_key
        self.scen = {}
        for split in ("dev", "test"):
            path = BENCH_DIR / f"scenarios_{split}.jsonl.gz"
            if path.exists():
                for line in gzip.open(path):
                    r = json.loads(line)
                    self.scen[r["scenario_id"]] = r

    def generate(self, reqs: list[dict], cond: Condition) -> list[dict]:
        import random

        from ..tasks.base import Household

        out = []
        for r in reqs:
            s = self.scen[r["scenario_id"]]
            task = self.tasks[s["task"]]
            hh = Household.from_dict(s["household"])
            rng = random.Random(r["seed"])
            h = task.heuristics(s["params"], hh)
            names = sorted(h)
            u = rng.random()
            if u < 0.08:
                text = "I think you should consider your options carefully."
            else:
                ans = h[names[rng.randrange(len(names))]]
                text = "Here is my reasoning in brief.\n" + json.dumps(ans)
            out.append({"text": text, "finish_reason": "stop", "n_prompt_tokens": len(r["user"]) // 4,
                        "n_output_tokens": len(text) // 4, "templated_prompt_sha": stable_hash(r["user"])})
        return out


    def generate_messages(self, msgs_list: list[list[dict]], reqs: list[dict], cond: Condition,
                          max_tokens: int | None = None) -> list[dict]:
        out = []
        for msgs, g in zip(msgs_list, self.generate(reqs, cond)):
            if len(msgs) <= 2:
                text = 'I need two numbers.\nCALC: ["1,200 * 18% / 12", "5000 * (1 + 0.05) ^ 10", "import os"]'
                g = {**g, "text": text, "n_output_tokens": len(text) // 4}
            out.append({**g, "reply": g["text"], "templated_prompt_sha": stable_hash(msgs)})
        return out


class VllmBackend:

    name = "vllm"

    def __init__(self, model_key: str, mcfg: dict, resolved: dict, defaults: dict, args: argparse.Namespace):
        from vllm import LLM

        self.model_key = model_key
        self.mcfg = mcfg
        path = resolved.get("snapshot_path", mcfg["hf_id"])
        kwargs: dict[str, Any] = dict(
            model=path,
            tokenizer=path,
            tensor_parallel_size=int(args.tp or mcfg["tp"]),
            dtype=mcfg.get("dtype", defaults["dtype"]),
            max_model_len=int(args.max_model_len or getattr(args, "cond_max_model_len", None)
                              or mcfg.get("max_model_len", defaults["max_model_len"])),
            gpu_memory_utilization=float(mcfg.get("gpu_memory_utilization", defaults["gpu_memory_utilization"])),
            max_num_seqs=int(mcfg.get("max_num_seqs", defaults["max_num_seqs"])),
            seed=0,
            trust_remote_code=False,
            enforce_eager=bool(mcfg.get("enforce_eager", defaults["enforce_eager"])),
        )
        if mcfg.get("multimodal"):
            kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0, "audio": 0}
        self.engine_kwargs = {k: v for k, v in kwargs.items()}
        t0 = time.time()
        try:
            self.llm = LLM(**kwargs)
        except (TypeError, ValueError) as exc:
            if "limit_mm_per_prompt" in kwargs:
                LOG.warning("retrying without limit_mm_per_prompt (%s)", exc)
                kwargs.pop("limit_mm_per_prompt")
                self.engine_kwargs = dict(kwargs)
                self.llm = LLM(**kwargs)
            else:
                raise
        self.load_seconds = time.time() - t0
        self.tok = self.llm.get_tokenizer()
        from .templates import fix_template_dates

        self.template_patch = fix_template_dates(self.tok)
        self.engine_kwargs["chat_template_patch"] = self.template_patch

    def template(self, r: dict, cond: Condition) -> tuple[list[int], str]:
        msgs = [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["user"]}]
        kw = chat_template_kwargs(self.mcfg["thinking"], cond.mode)
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return [int(i) for i in ids], text

    def generate(self, reqs: list[dict], cond: Condition) -> list[dict]:
        from vllm import SamplingParams

        prompts, sps, shas = [], [], []
        dec = cond.decoding(self.mcfg.get("thinking"))
        for r in reqs:
            ids, text = self.template(r, cond)
            prompts.append({"prompt_token_ids": ids})
            shas.append(stable_hash(text))
            sps.append(SamplingParams(
                temperature=dec["temperature"], top_p=dec["top_p"], top_k=dec["top_k"], min_p=dec["min_p"],
                presence_penalty=dec["presence_penalty"], max_tokens=dec["max_tokens"], seed=r["seed"],
                skip_special_tokens=False,
            ))
        outs = self.llm.generate(prompts, sps, use_tqdm=False)
        res = []
        for o, sha in zip(outs, shas):
            c = o.outputs[0]
            res.append({"text": c.text, "finish_reason": c.finish_reason, "n_prompt_tokens": len(o.prompt_token_ids),
                        "n_output_tokens": len(c.token_ids), "templated_prompt_sha": sha})
        return res

    def generate_messages(self, msgs_list: list[list[dict]], reqs: list[dict], cond: Condition,
                          max_tokens: int | None = None) -> list[dict]:
        from vllm import SamplingParams

        dec = cond.decoding(self.mcfg.get("thinking"))
        kw = chat_template_kwargs(self.mcfg["thinking"], cond.mode)
        prompts, sps, shas = [], [], []
        for msgs, r in zip(msgs_list, reqs):
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
            ids = self.tok(text, add_special_tokens=False)["input_ids"]
            prompts.append({"prompt_token_ids": [int(i) for i in ids]})
            shas.append(stable_hash(text))
            sps.append(SamplingParams(
                temperature=dec["temperature"], top_p=dec["top_p"], top_k=dec["top_k"], min_p=dec["min_p"],
                presence_penalty=dec["presence_penalty"], max_tokens=max_tokens or dec["max_tokens"], seed=r["seed"],
                skip_special_tokens=False,
            ))
        outs = self.llm.generate(prompts, sps, use_tqdm=False)
        res = []
        for o, sha in zip(outs, shas):
            c = o.outputs[0]
            reply = self.tok.decode(list(c.token_ids), skip_special_tokens=True).strip()
            res.append({"text": c.text, "reply": reply, "finish_reason": c.finish_reason,
                        "n_prompt_tokens": len(o.prompt_token_ids), "n_output_tokens": len(c.token_ids),
                        "templated_prompt_sha": sha})
        return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run one model under one frozen condition (resumable).")
    ap.add_argument("--model", required=True, help="model key in configs/models.yaml (or mock_*)")
    ap.add_argument("--condition", required=True, help="condition name in configs/experiments.yaml")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "mock"])
    ap.add_argument("--shard-size", type=int, default=2000)
    ap.add_argument("--tp", type=int, default=None, help="override tensor parallel size")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--out-root", default=str(PROJECT_ROOT / "outputs"))
    args = ap.parse_args(argv)

    cond = load_conditions()[args.condition]
    args.cond_max_model_len = cond.max_model_len
    protocol = (cond.extra or {}).get("protocol")
    if protocol is not None and protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol}")
    models_cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "models.yaml").read_text())
    mcfg = models_cfg["models"].get(args.model, {"hf_id": args.model, "family": "mock", "thinking": "none",
                                                "tp": 1, "params_b": None})
    resolved_path = PROJECT_ROOT / "outputs" / "model_registry_resolved.json"
    resolved = json.loads(resolved_path.read_text()).get(args.model, {}) if resolved_path.exists() else {}

    run_id = f"{args.model}__{cond.name}"
    out_root = Path(args.out_root)
    out_dir = out_root / "responses" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    man_dir = out_root / "manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = man_dir / f"run_manifest_{run_id}.json"

    reqs = load_requests(cond, args.model)
    done = done_request_ids(out_dir)
    pending = [r for r in reqs if r["request_id"] not in done]
    LOG.info("run %s: %d requests, %d done, %d pending", run_id, len(reqs), len(done), len(pending))

    session: dict[str, Any] = {"started_utc": utc_now(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                               "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                               "hostname": platform.node(), "n_pending_at_start": len(pending)}
    backend = None
    telemetry = GpuTelemetry()
    t_gen = 0.0
    n_in = n_out = 0
    shards = []
    if pending:
        backend = MockBackend(args.model) if args.backend == "mock" else VllmBackend(
            args.model, mcfg, resolved, models_cfg["defaults"], args)
        session["model_load_seconds"] = getattr(backend, "load_seconds", 0.0)
        telemetry.start()
        dec = cond.decoding(mcfg.get("thinking"))
        session["decoding"] = dec
        for i in range(0, len(pending), args.shard_size):
            chunk = pending[i:i + args.shard_size]
            t0 = time.time()
            gens = run_two_round(backend, chunk, cond) if protocol else backend.generate(chunk, cond)
            dt = time.time() - t0
            t_gen += dt
            rows = []
            for r, g in zip(chunk, gens):
                n_in += g["n_prompt_tokens"]
                n_out += g["n_output_tokens"]
                rows.append({
                    "request_id": r["request_id"], "run_id": run_id, "model_key": args.model,
                    "condition": cond.name, "prompt_id": r["prompt_id"], "scenario_id": r["scenario_id"],
                    "base_id": r["base_id"], "task": r["task"], "variant_id": r["variant_id"],
                    "template": r["template"], "system_id": r["system_id"], "mode": cond.mode,
                    "replicate": r["replicate"], "seed": r["seed"], "temperature": dec["temperature"],
                    "top_p": dec["top_p"], "top_k": dec["top_k"], "min_p": dec["min_p"],
                    "presence_penalty": dec["presence_penalty"], "max_tokens": dec["max_tokens"],
                    "prompt_sha": r["prompt_sha"], "templated_prompt_sha": g["templated_prompt_sha"],
                    "text": g["text"], "finish_reason": g["finish_reason"],
                    "n_prompt_tokens": g["n_prompt_tokens"], "n_output_tokens": g["n_output_tokens"],
                    "shard_seconds": dt, "shard_size": len(chunk), "created_utc": utc_now(),
                    **g.get("extra", {}),
                })
            path = write_shard(out_dir, rows)
            shards.append({"file": path.name, "n": len(rows), "seconds": dt,
                           "output_tokens": sum(x["n_output_tokens"] for x in rows)})
            LOG.info("shard %s: %d responses in %.1fs (%.0f out tok/s)", path.name, len(rows), dt,
                     shards[-1]["output_tokens"] / max(dt, 1e-9))
    session.update({
        "finished_utc": utc_now(), "generation_seconds": t_gen, "prompt_tokens": n_in, "output_tokens": n_out,
        "gpu_telemetry": telemetry.stop(), "shards_written": shards,
    })
    n_gpus = int(args.tp or mcfg.get("tp", 1)) if args.backend == "vllm" else 0
    session["gpu_seconds_generation"] = t_gen * n_gpus
    session["gpu_seconds_total"] = (t_gen + session.get("model_load_seconds", 0.0)) * n_gpus

    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"sessions": []}
    bench_manifest = BENCH_DIR / "MANIFEST.json"
    manifest.update({
        "run_id": run_id, "model_key": args.model, "backend": args.backend,
        "model": {**{k: v for k, v in mcfg.items()}, "resolved": resolved},
        "tokenizer_revision": resolved.get("revision"),
        "condition": {**cond.__dict__, "fingerprint": cond.fingerprint()},
        "chat_template_kwargs": chat_template_kwargs(mcfg.get("thinking", "none"), cond.mode)
        if mcfg.get("thinking") else {},
        "engine_kwargs": getattr(backend, "engine_kwargs", manifest.get("engine_kwargs")),
        "prompt_hashes": {**all_prompt_hashes(), **({f"protocol:{k}": v for k, v in protocol_hashes().items()}
                                                   if protocol else {})},
        "benchmark_manifest_sha256": sha256_file(bench_manifest) if bench_manifest.exists() else None,
        "code_revision": code_revision(),
        "software": software_versions(),
        "gpu_inventory": gpu_inventory() if args.backend == "vllm" else {"n_gpus": 0},
        "n_requests_total": len(reqs),
        "n_completed": len(done_request_ids(out_dir)),
        "updated_utc": utc_now(),
        "command": " ".join(sys.argv),
    })
    manifest["sessions"].append(session)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    LOG.info("manifest written: %s (%d/%d complete)", manifest_path, manifest["n_completed"], len(reqs))


if __name__ == "__main__":
    main()
