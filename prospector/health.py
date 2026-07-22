"""Health visibility for the dashboard, so a web-only user sees a misconfiguration
without SSHing in to run ``cli.py selfcheck``.

Two layers:
  * ``config_status()`` - instant, no network: is the LLM key present, is a search
    backend configured, is Telegram wired. Rendered server-side as a chip.
  * ``snapshot()`` - a LIVE but cached probe of the free search backbone (Google
    News RSS + SearXNG), served at ``/health`` and used to enrich the chip via JS.
    Cached in-process (TTL) so a page load never triggers a fresh sweep; never
    raises (a flaky backend must not 500 the dashboard).
"""

from __future__ import annotations

import logging
import time

from . import config

log = logging.getLogger("prospector.health")

_TTL = 120.0
_CACHE: dict = {"ts": 0.0, "data": None}


def reset() -> None:
    """Clear the cached snapshot (used by tests and after a config change)."""
    _CACHE["ts"] = 0.0
    _CACHE["data"] = None


def config_status() -> dict:
    """No-network readiness flags for the chip."""
    return {
        "llm": config.have_llm(),
        "search_configured": bool(config.SEARXNG_URL),
        "telegram": bool(config.TELEGRAM_TOKEN and config.TELEGRAM_USER_ID),
        "email_autosend": config.EMAIL_AUTOSEND,
        "llm_model": config.DEEPSEEK_MODEL,
    }


def _probe_search() -> tuple[bool, bool]:
    """Light live probe: does each free backend return at least one result?"""
    from . import search

    gnews_ok = False
    gnews = getattr(search, "_gnews", None)
    if gnews is not None:
        try:
            gnews_ok = bool(gnews("proptech funding", 1))
        except Exception as e:  # noqa: BLE001
            log.debug("gnews health probe failed: %s", type(e).__name__)

    sx_ok = False
    sx = getattr(search, "_searxng", None)
    if sx is not None:
        try:
            sx_ok = bool(sx("proptech", limit=1, base_url=config.SEARXNG_URL))
        except Exception as e:  # noqa: BLE001
            log.debug("searxng health probe failed: %s", type(e).__name__)

    return gnews_ok, sx_ok


def snapshot(use_cache: bool = True) -> dict:
    """Live (cached) health snapshot. Never raises."""
    now = time.time()
    if use_cache and _CACHE["data"] is not None and (now - _CACHE["ts"]) < _TTL:
        return _CACHE["data"]
    try:
        gnews_ok, sx_ok = _probe_search()
    except Exception:  # noqa: BLE001
        gnews_ok = sx_ok = False
    data = dict(config_status())
    data.update({
        "gnews": gnews_ok,
        "searxng": sx_ok,
        "search_ok": gnews_ok or sx_ok,
    })
    _CACHE["ts"] = now
    _CACHE["data"] = data
    return data
