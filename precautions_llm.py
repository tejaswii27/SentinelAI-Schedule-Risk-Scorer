"""
Contextual precaution ranking (OpenRouter-backed, guardrail-preserving)
-----------------------------------------------------------------------
recommendations.py deliberately keeps precaution TEXT fixed and reviewed:
    "recommendations must be standard safe practices only, never freely
    generated, per the project's guardrails"

This module does NOT relax that. It uses an LLM only to SELECT, ORDER,
and BRIEFLY EXPLAIN precautions that already exist in the vetted
candidate pool (base activity list + scenario_engine's flag-triggered
list) — it is never allowed to author a new precaution string. The
candidate pool is passed in the prompt; the model must return only
verbatim items from that pool.

If OpenRouter is not configured, unreachable, slow, or returns anything
that fails validation (e.g. an item not in the candidate pool), this
falls back to the existing deterministic ordering from scenario_engine.
The app must never depend on this call succeeding.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from openrouter_client import chat_completion_json, is_configured
from scenario_engine import get_combined_mitigations

SYSTEM_PROMPT = (
    "You are a construction-safety precaution prioritizer. You will be given "
    "a task's context and a fixed pool of pre-approved precautions. "
    "Your ONLY job is to select and order the most relevant items FROM THAT "
    "POOL for this specific context, and add a short (<15 words) reason for "
    "each choice. You must NEVER invent a precaution that is not verbatim "
    "in the provided pool. Respond only as JSON: "
    '{"ranked": [{"precaution": "<verbatim pool item>", "reason": "<why this matters here>"}]}'
)


def _build_user_prompt(context: Dict, pool: List[str]) -> str:
    return json.dumps({
        "activity": context.get("activity"),
        "location_type": context.get("location_type"),
        "shift_time": context.get("shift_time"),
        "predicted_severity": context.get("predicted_severity"),
        "risk_flags": context.get("risk_flags", []),
        "notes": context.get("notes", ""),
        "candidate_pool": pool,
        "instructions": "Return every pool item, ordered most- to least-relevant to THIS context.",
    })


def get_contextual_precautions(
    activity: str,
    risk_flags: Optional[List[str]] = None,
    location_type: str = "",
    shift_time: str = "",
    predicted_severity: str = "",
    notes: str = "",
    n_base: int = 3,
) -> Dict:
    """Returns {"precautions": [str, ...], "reasons": {precaution: reason} or {},
    "source": "llm" | "fallback", "error": str | None}.

    Always returns a usable precaution list, whether or not the LLM call
    succeeds -- callers never need their own fallback logic.
    """
    risk_flags = risk_flags or []
    pool = get_combined_mitigations(activity, risk_flags, n_base=n_base)

    if not is_configured():
        return {"precautions": pool, "reasons": {}, "source": "fallback",
                "error": "OpenRouter not configured (OPENROUTER_API_KEY unset)."}

    context = {
        "activity": activity, "location_type": location_type, "shift_time": shift_time,
        "predicted_severity": predicted_severity, "risk_flags": risk_flags, "notes": notes,
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(context, pool)},
    ]

    ok, parsed, err = chat_completion_json(messages)
    if not ok or not parsed or "ranked" not in parsed:
        return {"precautions": pool, "reasons": {}, "source": "fallback",
                "error": err or "Malformed response from model."}

    # Validate: every returned item must be verbatim in the candidate pool.
    # Anything else is dropped -- this is the guardrail enforcement point.
    ranked, reasons = [], {}
    pool_set = set(pool)
    for item in parsed["ranked"]:
        text = item.get("precaution", "")
        if text in pool_set and text not in ranked:
            ranked.append(text)
            if item.get("reason"):
                reasons[text] = item["reason"]

    # Append any pool items the model dropped, so nothing vetted is lost.
    for item in pool:
        if item not in ranked:
            ranked.append(item)

    if not ranked:
        return {"precautions": pool, "reasons": {}, "source": "fallback",
                "error": "Model response contained no valid pool items."}

    return {"precautions": ranked, "reasons": reasons, "source": "llm", "error": None}
