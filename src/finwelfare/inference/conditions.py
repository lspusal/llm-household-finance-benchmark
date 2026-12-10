from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ..utils import PROJECT_ROOT, stable_hash


@dataclass(frozen=True)
class Condition:
    name: str
    prompt_set: str
    mode: str
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    max_tokens: int = 1536
    max_model_len: int | None = None
    replicates: int = 1
    variants: tuple[str, ...] | None = None
    tasks: tuple[str, ...] | None = None
    subset: str | None = None
    limit: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def decoding(self, thinking_style: str | None = None) -> dict[str, Any]:
        d = {"temperature": self.temperature, "top_p": self.top_p, "top_k": self.top_k, "min_p": 0.0,
             "presence_penalty": 0.0, "max_tokens": self.max_tokens}
        overrides = (self.extra or {}).get("decoding_by_style", {})
        if thinking_style in overrides:
            d.update(overrides[thinking_style])
        return d

    def fingerprint(self) -> str:
        return stable_hash({k: (v if not isinstance(v, tuple) else list(v)) for k, v in self.__dict__.items()})


def load_conditions(path: str | Path | None = None) -> dict[str, Condition]:
    path = Path(path) if path else PROJECT_ROOT / "configs" / "experiments.yaml"
    raw = yaml.safe_load(Path(path).read_text())
    out = {}
    for name, c in raw["conditions"].items():
        c = dict(c)
        for key in ("variants", "tasks"):
            if c.get(key) is not None:
                c[key] = tuple(c[key])
        out[name] = Condition(name=name, **c)
    return out


def chat_template_kwargs(thinking_style: str, mode: str) -> dict[str, Any]:
    if thinking_style == "qwen":
        if mode in ("nothink", "default"):
            return {"enable_thinking": False}
        if mode == "think":
            return {"enable_thinking": True}
    if thinking_style == "gemma":
        if mode in ("nothink", "default"):
            return {"enable_thinking": False}
        if mode == "think":
            return {"enable_thinking": True}
    if thinking_style == "gptoss":
        if mode in ("nothink", "default", "reason_low"):
            return {"reasoning_effort": "low"}
        if mode in ("think", "reason_high"):
            return {"reasoning_effort": "high"}
        if mode == "reason_medium":
            return {"reasoning_effort": "medium"}
    if thinking_style == "none":
        if mode in ("nothink", "default"):
            return {}
        raise ValueError("model has no reasoning mode")
    raise ValueError(f"unsupported combination: {thinking_style}/{mode}")
