from __future__ import annotations

import re

from ..utils import sha256_text

REFERENCE_DATE = {"%Y-%m-%d": "2026-09-23", "%d %b %Y": "23 Sep 2026", "%d %B %Y": "23 September 2026"}


def fix_template_dates(tokenizer) -> dict:
    tpl = tokenizer.chat_template
    if not isinstance(tpl, str):
        return {"patched": False, "reason": "no string template"}
    original = tpl
    n = 0
    for fmt, value in REFERENCE_DATE.items():
        pattern = re.compile(r'strftime_now\(\s*["\']' + re.escape(fmt) + r'["\']\s*\)')
        tpl, k = pattern.subn('"' + value + '"', tpl)
        n += k
    leftover = "strftime_now(" in tpl and "strftime_now is defined" not in tpl.replace("strftime_now(", "", 0)
    tokenizer.chat_template = tpl
    return {"patched": n > 0, "n_replacements": n, "reference_date": REFERENCE_DATE["%Y-%m-%d"],
            "original_sha256": sha256_text(original), "patched_sha256": sha256_text(tpl),
            "unpatched_strftime_calls": len(re.findall(r"strftime_now\(", tpl)) if leftover else 0}
