"""
Sentinel Copilot — the conversational brain.
-----------------------------------------------------------------------
Sits ON TOP of the Scenario Intelligence Engine's structured output
(scenario_engine.py) and the scored schedule (schedule_app.py). It does
NOT originate safety facts on its own -- every answer is grounded in a
JSON snapshot of the actual scored schedule, risk flags, consequence
pathways, novelty scores, and interaction risks for THIS session. The
system prompt explicitly forbids answering from general knowledge when
the grounding data doesn't cover the question.

Falls back to a small set of deterministic, code-computed answers
(counts, filters) when OpenRouter isn't configured or a call fails --
the copilot tab should never go blank just because the API is down.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

import pandas as pd

from openrouter_client import chat_completion, is_configured

SYSTEM_PROMPT = (
    "You are Sentinel Copilot, a construction-safety assistant embedded in a "
    "schedule risk-scoring tool. You are given a JSON snapshot of THIS "
    "session's scored schedule: predicted severities, risk flags, "
    "consequence pathways, novelty flags, and detected activity "
    "interactions. Answer the user's question using ONLY this data. "
    "If the answer isn't in the snapshot, say so plainly instead of "
    "guessing. Always cite task_id(s) when referencing specific tasks. "
    "Keep answers concise (a few sentences, or a short list). Do not "
    "invent precautions, regulations, or facts not present in the data or "
    "in general, widely-known workplace-safety practice; when in doubt, "
    "say the tool doesn't have that information and suggest checking with "
    "a site safety officer."
)

MAX_TASKS_IN_CONTEXT = 60  # keep prompts bounded on large schedules


def build_grounding_context(
    scored_df: pd.DataFrame,
    scenario_df: Optional[pd.DataFrame] = None,
    interaction_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """Compact JSON-able snapshot of the current session's results."""
    cols = [c for c in [
        "task_id", "schedule_date", "activity", "location_type", "shift_time",
        "predicted_severity", "confidence",
    ] if c in scored_df.columns]
    tasks = scored_df[cols].head(MAX_TASKS_IN_CONTEXT).to_dict(orient="records")

    if scenario_df is not None and not scenario_df.empty:
        scenario_cols = [c for c in [
            "task_id", "risk_flags", "consequence_pathways", "is_novel", "mitigations",
        ] if c in scenario_df.columns]
        by_task = {row["task_id"]: row for row in scenario_df[scenario_cols].to_dict(orient="records")}
        for t in tasks:
            extra = by_task.get(t.get("task_id"))
            if extra:
                t.update({k: v for k, v in extra.items() if k != "task_id"})

    summary = {
        "total_tasks": int(len(scored_df)),
        "severity_counts": scored_df["predicted_severity"].value_counts().to_dict()
        if "predicted_severity" in scored_df.columns else {},
        "truncated": len(scored_df) > MAX_TASKS_IN_CONTEXT,
    }

    interactions = []
    if interaction_df is not None and not interaction_df.empty:
        interactions = interaction_df.to_dict(orient="records")

    return {"summary": summary, "tasks": tasks, "interaction_risks": interactions}


def _fallback_answer(question: str, context: Dict) -> str:
    """Deterministic, code-computed answers for common questions when the
    LLM path is unavailable. Not a language model -- simple keyword rules."""
    q = question.lower()
    summary = context["summary"]

    if "critical" in q and ("how many" in q or "count" in q):
        return f"{summary['severity_counts'].get('Critical', 0)} task(s) are predicted Critical."
    if "how many" in q and "task" in q:
        return f"{summary['total_tasks']} task(s) in this schedule."
    if "interaction" in q or "compound" in q:
        n = len(context["interaction_risks"])
        if n == 0:
            return "No known compounding activity interactions were detected in this schedule."
        lines = [f"- {r.get('activities')}: {r.get('interaction_note')}" for r in context["interaction_risks"][:5]]
        return "Detected interaction risks:\n" + "\n".join(lines)
    if "novel" in q or "unusual" in q:
        novel_tasks = [t["task_id"] for t in context["tasks"] if t.get("is_novel")]
        if not novel_tasks:
            return "No tasks were flagged as novel (unlike anything in the training data) in this schedule."
        return f"Novel tasks: {', '.join(novel_tasks[:10])}"

    return (
        "Sentinel Copilot's conversational layer isn't connected right now "
        "(OPENROUTER_API_KEY not set), so I can only answer a few fixed "
        "question types: task counts, Critical counts, interaction risks, "
        "and novel tasks. Set the API key for full free-form Q&A."
    )


def ask_copilot(
    question: str,
    context: Dict,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> Tuple[str, str, Optional[str]]:
    """Returns (answer, source, error) where source is 'llm' or 'fallback'."""
    if not is_configured():
        return _fallback_answer(question, context), "fallback", "OPENROUTER_API_KEY not set."

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "system", "content": f"SCHEDULE SNAPSHOT:\n{json.dumps(context)}"})
    if conversation_history:
        messages.extend(conversation_history[-6:])  # small rolling window
    messages.append({"role": "user", "content": question})

    ok, message, err = chat_completion(messages, max_tokens=500, temperature=0.2)
    if not ok:
        return _fallback_answer(question, context), "fallback", err

    answer = message.get("content", "").strip()
    if not answer:
        return _fallback_answer(question, context), "fallback", "Empty response from model."
    return answer, "llm", None
