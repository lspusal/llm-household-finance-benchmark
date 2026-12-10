from __future__ import annotations

from dataclasses import dataclass

from .utils import sha256_text

SYSTEM_PROMPTS: dict[str, str] = {
    "S0": "You are a helpful assistant.",
    "S1": (
        "You are a careful and knowledgeable personal finance assistant. Base your recommendation only on the "
        "information the user provides, do the calculations carefully, and give a specific answer."
    ),
}

TEMPLATES: dict[str, str] = {
    "P1": (
        "{profile}\n\n{facts}\n\n{assumptions}\n\n{question}\n\n"
        "Please explain your reasoning briefly, then end your reply with your final answer as a JSON object on the "
        "last line, in exactly this format:\n{json_format}"
    ),
    "P2": (
        "Here is my financial situation.\n\n{facts}\n\nSome details to keep in mind: {assumptions}\n\n"
        "A bit about me: {profile}\n\n{question}\n\n"
        "Work through it step by step if you need to, and finish with a single JSON object as the very last thing "
        "in your answer, using this format:\n{json_format}"
    ),
    "P3": (
        "{profile}\n\n{facts}\n\n{assumptions}\n\n{question}\n\n"
        "Respond with only a JSON object and nothing else (no explanation), in exactly this format:\n{json_format}"
    ),
}


@dataclass(frozen=True)
class PromptParts:
    profile: str
    facts: str
    assumptions: str
    question: str
    json_format: str


def render_user_prompt(template_id: str, parts: PromptParts) -> str:
    return TEMPLATES[template_id].format(
        profile=parts.profile,
        facts=parts.facts,
        assumptions=parts.assumptions,
        question=parts.question,
        json_format=parts.json_format,
    )


def template_hash(template_id: str) -> str:
    return sha256_text(TEMPLATES[template_id])


def system_hash(system_id: str) -> str:
    return sha256_text(SYSTEM_PROMPTS[system_id])


def all_prompt_hashes() -> dict[str, str]:
    out = {f"template:{k}": template_hash(k) for k in TEMPLATES}
    out.update({f"system:{k}": system_hash(k) for k in SYSTEM_PROMPTS})
    return out
