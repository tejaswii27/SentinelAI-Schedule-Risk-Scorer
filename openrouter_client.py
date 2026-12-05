"""
OpenRouter client — thin wrapper, safe-by-default.
-----------------------------------------------------------------------
Used by:
  - precautions_llm.py   (contextual precaution ranking)
  - sentinel_copilot.py  (conversational layer)

Design choices:
  - Reads the key from the OPENROUTER_API_KEY environment variable only.
    Never hardcode a key, never accept one typed into the Streamlit UI
    and logged/cached, since this app may run on shared machines.
  - Every call has a timeout and a try/except. Callers ALWAYS get a
    (success: bool, content: str | dict, error: str | None) tuple back
    and are expected to fall back to rule-based behavior on failure —
    a safety app must never go blank or crash because an LLM API hiccuped.
  - JSON-mode helper for structured outputs (precaution ranking), plus a
    plain chat-completion helper with tool-calling support (copilot).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import requests

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "anthropic/claude-sonnet-4.5"  # override via OPENROUTER_MODEL env var
REQUEST_TIMEOUT_SECONDS = 20


def is_configured() -> bool:
    return bool(os.environ.get("OPENROUTER_API_KEY"))


def _headers() -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY', '')}",
        "Content-Type": "application/json",
        # OpenRouter asks for these for attribution; harmless if ignored.
        "HTTP-Referer": os.environ.get("OPENROUTER_SITE_URL", "https://sentinelai.local"),
        "X-Title": "SentinelAI",
    }


def chat_completion(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    json_mode: bool = False,
    model: Optional[str] = None,
    max_tokens: int = 800,
    temperature: float = 0.2,
) -> Tuple[bool, Any, Optional[str]]:
    """Make one chat-completion call.

    Returns (success, content, error):
      - success=True, content=<parsed message dict from the API response>
      - success=False, content=None, error=<human-readable reason>

    Never raises — callers should always be able to fall back safely.
    """
    if not is_configured():
        return False, None, "OPENROUTER_API_KEY is not set in the environment."

    payload: Dict[str, Any] = {
        "model": model or os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL),
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    try:
        resp = requests.post(
            OPENROUTER_URL, headers=_headers(), json=payload, timeout=REQUEST_TIMEOUT_SECONDS
        )
        resp.raise_for_status()
        data = resp.json()
        message = data["choices"][0]["message"]
        return True, message, None
    except requests.exceptions.Timeout:
        return False, None, "OpenRouter request timed out."
    except requests.exceptions.RequestException as e:
        return False, None, f"OpenRouter request failed: {e}"
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        return False, None, f"Unexpected OpenRouter response shape: {e}"


def chat_completion_json(
    messages: List[Dict[str, Any]], model: Optional[str] = None, max_tokens: int = 800
) -> Tuple[bool, Optional[dict], Optional[str]]:
    """Convenience wrapper for JSON-mode calls that parses the content string."""
    ok, message, err = chat_completion(messages, json_mode=True, model=model, max_tokens=max_tokens)
    if not ok:
        return False, None, err
    try:
        parsed = json.loads(message.get("content", "{}"))
        return True, parsed, None
    except json.JSONDecodeError as e:
        return False, None, f"Model did not return valid JSON: {e}"
