"""DeepSeek chat client (OpenAI-compatible).

Two entry points:
- chat(messages, ...) -> str         free-form completion
- json(messages, schema_hint, ...)   -> dict|list, parsed JSON (json_object mode)

DeepSeek is the default provider (cheap, OpenAI-compatible). For pure JSON
extraction we use DeepSeek's native json_object mode, which is reliable for the
structured-extraction tasks in this pipeline. Any OpenAI-compatible endpoint can
be swapped in via DEEPSEEK_URL / DEEPSEEK_MODEL.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import requests

from . import config

log = logging.getLogger("prospector.llm")


class LLMError(RuntimeError):
    pass


def _post(payload: dict, timeout: int) -> dict:
    if not config.DEEPSEEK_API_KEY:
        raise LLMError("DEEPSEEK_API_KEY not configured")
    headers = {
        "Authorization": f"Bearer {config.DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            r = requests.post(config.DEEPSEEK_URL, json=payload, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            # 429 / 5xx -> retry with backoff; 4xx (else) -> fail fast
            if r.status_code == 429 or r.status_code >= 500:
                last_exc = LLMError(f"HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(0.8 * (2 ** attempt))
                continue
            raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
        except requests.RequestException as e:
            last_exc = e
            time.sleep(0.8 * (2 ** attempt))
    raise LLMError(f"LLM request failed after retries: {last_exc}")


def chat(
    messages: list[dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 1200,
    model: str | None = None,
    timeout: int = 60,
) -> str:
    """Return the assistant message content for a chat completion."""
    payload = {
        "model": model or config.DEEPSEEK_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = _post(payload, timeout)
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError) as e:
        raise LLMError(f"Unexpected LLM response shape: {e}")


def complete(prompt: str, *, system: str | None = None, **kw) -> str:
    """Convenience: single-prompt completion."""
    msgs: list[dict] = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": prompt})
    return chat(msgs, **kw)


def json_complete(
    prompt: str,
    *,
    system: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1500,
    timeout: int = 60,
) -> Any:
    """Return parsed JSON using DeepSeek's json_object mode.

    Raises LLMError if the model returns unparseable JSON after one repair retry.
    The prompt MUST instruct the model to emit JSON (json_object mode requires
    the word "json" somewhere in the conversation).
    """
    sys_msg = (system or "") + "\nRespond ONLY with valid minified JSON. No prose, no markdown fences."
    msgs = [
        {"role": "system", "content": sys_msg.strip()},
        {"role": "user", "content": prompt},
    ]
    payload = {
        "model": config.DEEPSEEK_MODEL,
        "messages": msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    data = _post(payload, timeout)
    raw = data["choices"][0]["message"]["content"]
    return _parse_json(raw)


def _parse_json(raw: str) -> Any:
    raw = raw.strip()
    # Strip accidental markdown fences if a model ignores json mode.
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Best-effort: extract the first {...} or [...] block.
        for opener, closer in (("{", "}"), ("[", "]")):
            i, j = raw.find(opener), raw.rfind(closer)
            if 0 <= i < j:
                try:
                    return json.loads(raw[i : j + 1])
                except json.JSONDecodeError:
                    continue
        raise LLMError(f"Could not parse JSON from LLM output: {raw[:200]}")
