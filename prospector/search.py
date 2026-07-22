"""Free-first web search — the injectable ``search_fn`` for scrapekit.

Order: SearXNG (free, self-host) -> Serper (paid, only if a key exists and
SearXNG came back empty). Always returns ``[{"url","title","description"}]`` and
never raises (a flaky backend must never kill a harvest run).

Resilience (the free SearXNG is rate-limited on datacenter IPs — its upstream
engines get CAPTCHA-suspended after bursts):
  - a disk cache (TTL) makes re-runs idempotent and survives cooldowns;
  - inter-call pacing spreads live queries so a detection sweep does not burst
    and trip the limiter.

The signature ``search(query, *, limit, time_range, language)`` matches exactly
what ``scrapekit.social.news._call_search`` invokes, so this module is a drop-in
``search_fn`` for ``news.harvest`` / ``news.follow`` / ``monitor.monitor``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import urllib.parse

import httpx
import requests

from . import config

log = logging.getLogger("prospector.search")

os.environ.setdefault("SCRAPEKIT_SEARXNG_URL", config.SEARXNG_URL)

try:
    from scrapekit.social.search import searxng_search as _searxng
except Exception:  # pragma: no cover
    _searxng = None

# --- robust env parsing -----------------------------------------------------
def _env_num(name: str, default, cast):
    """Parse an int/float env var, never crashing import on a malformed value.

    A bad ``PROSPECTOR_SEARCH_TTL=abc`` must not take down every process that merely
    imports this module; fall back to the documented default and log once.
    """
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return cast(raw)
    except (TypeError, ValueError):
        log.warning("invalid %s=%r, using default %r", name, raw, default)
        return default


# --- pacing (avoid bursting the SearXNG limiter) ----------------------------
# The web request thread, the background job thread, and the health probe can all
# call search() concurrently now, so the process-global pacing clock and circuit
# breaker are guarded by a lock (read-modify-write would otherwise race).
_state_lock = threading.Lock()
_MIN_INTERVAL = _env_num("PROSPECTOR_SEARCH_MIN_INTERVAL", 1.0, float)
_last_call = [0.0]

# --- cache ------------------------------------------------------------------
_CACHE_DIR = config.DATA_DIR / ".search_cache"
_CACHE_TTL = _env_num("PROSPECTOR_SEARCH_TTL", 6 * 3600, int)


def _pace() -> None:
    # Serialize pacing across threads: holding the lock while sleeping is the
    # intent (concurrent callers must not all fire at once and trip the limiter).
    with _state_lock:
        dt = time.monotonic() - _last_call[0]
        if dt < _MIN_INTERVAL:
            time.sleep(_MIN_INTERVAL - dt)
        _last_call[0] = time.monotonic()


def _key(query: str, limit: int, time_range, language) -> str:
    raw = f"{query}|{limit}|{time_range}|{language}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _cache_read(key: str):
    f = _CACHE_DIR / f"{key}.json"
    if not f.exists():
        return None
    try:
        if (time.time() - f.stat().st_mtime) > _CACHE_TTL:
            return None
        payload = json.loads(f.read_text())
        # do not serve empty cached results: an empty hit usually means the
        # engines were throttled at write time; let a later call retry live.
        return payload or None
    except Exception:  # noqa: BLE001
        return None


def _cache_write(key: str, results: list[dict]) -> None:
    if not results:
        return
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (_CACHE_DIR / f"{key}.json").write_text(json.dumps(results, ensure_ascii=False))
    except Exception:  # noqa: BLE001
        pass


# --- SearXNG circuit breaker -------------------------------------------------
# The shared SearXNG is rate-limited; hammering it after it starts failing is
# both slow and a bad-citizen move. After PROSPECTOR_SEARXNG_TRIP consecutive
# empty/raised SearXNG calls we trip a process-level flag and skip SearXNG for
# the rest of the run (gnews still carries every query). Any SearXNG success
# resets the counter. State is module-level so it persists across search()
# calls within a single sweep.
_SEARXNG_TRIP = _env_num("PROSPECTOR_SEARXNG_TRIP", 3, int)
_searxng_fails = [0]      # consecutive failure counter
_searxng_tripped = [False]  # once True, SearXNG is skipped for the rest of the run


def _searxng_breaker_reset() -> None:
    """Re-arm the breaker (success path, and a clean entry point for tests)."""
    _searxng_fails[0] = 0
    _searxng_tripped[0] = False


_GNEWS_ENABLED = os.environ.get("PROSPECTOR_GNEWS", "1") not in ("0", "false", "no")


# Map a scrapekit-style time_range to Google News' "when:" query operator.
_GNEWS_WHEN = {"day": "1d", "week": "7d", "month": "30d", "year": "1y"}


def _gnews(query: str, limit: int, language: str | None = None,
           time_range: str | None = None) -> list[dict]:
    """Google News RSS search: free, no key, datacenter-IP tolerant (unlike the
    SearXNG web engines which CAPTCHA-throttle). Returns dated, sourced news that
    is exactly where funding / leadership / expansion / hiring signals surface.

    ``time_range`` (day/week/month/year) is translated to Google News' ``when:``
    operator and appended to the query, so a "fresh news only" sweep does not let
    stale articles flow in as recent signal. None => no recency filter.
    """
    if not _GNEWS_ENABLED:
        return []
    lang = (language or "en").split("-")[0]
    when = _GNEWS_WHEN.get(time_range)
    q = f"{query} when:{when}" if when else query
    params = {"q": q, "hl": f"{lang}-US" if lang == "en" else lang, "gl": "US", "ceid": "US:en"}
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(params)
    try:
        import feedparser
        r = httpx.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (compatible; ProspectorBot/1.0)"})
        if r.status_code != 200:
            return []
        feed = feedparser.parse(r.text)
    except Exception as e:  # noqa: BLE001
        log.warning("gnews failed for %r: %s", query[:50], type(e).__name__)
        return []
    out = []
    for e in feed.entries[:limit]:
        src = (e.get("source", {}) or {}).get("title", "") if isinstance(e.get("source"), dict) else ""
        published = e.get("published", "") or ""
        summary = (e.get("summary", "") or "").strip()
        # Surface the publish date in the description so the LLM/heuristic can
        # read signal_date from it.
        desc = " ".join(p for p in [summary[:200], f"({src}, {published})" if published else ""] if p)
        out.append({"url": e.get("link", ""), "title": e.get("title", ""), "description": desc})
    return out


def _call_gnews(query: str, limit: int, language, time_range):
    """Invoke ``_gnews`` threading ``time_range`` only when it is accepted.

    Test doubles (and any older signature) may not declare ``time_range``;
    detect support via the signature and fall back to the legacy call so the
    breaker/recency wiring never breaks an injected ``_gnews``.
    """
    try:
        import inspect
        params = inspect.signature(_gnews).parameters
        if "time_range" in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return _gnews(query, limit, language, time_range=time_range)
    except (TypeError, ValueError):
        pass
    return _gnews(query, limit, language)


def _serper(query: str, limit: int) -> list[dict]:
    if not config.SERPER_API_KEY:
        return []
    try:
        r = requests.post(
            "https://google.serper.dev/search",
            json={"q": query, "num": limit},
            headers={"X-API-KEY": config.SERPER_API_KEY},
            timeout=15,
        )
        r.raise_for_status()
        return [{"url": i.get("link", ""), "title": i.get("title", ""),
                 "description": i.get("snippet", "")} for i in r.json().get("organic", [])]
    except Exception as e:  # noqa: BLE001
        log.warning("serper fallback failed: %s", type(e).__name__)
        return []


def _normalize(results) -> list[dict]:
    norm = []
    for r in results or []:
        if not isinstance(r, dict):
            continue
        url = (r.get("url") or r.get("link") or "").strip()
        if not url:
            continue
        norm.append({
            "url": url,
            "title": (r.get("title") or "").strip(),
            "description": (r.get("description") or r.get("snippet") or r.get("content") or "").strip(),
        })
    return norm


def search(
    query: str,
    *,
    limit: int = 10,
    time_range: str | None = None,
    language: str | None = None,
    use_cache: bool = True,
) -> list[dict]:
    """Free SearXNG first (cached + paced), Serper fallback. Never raises."""
    key = _key(query, limit, time_range, language)
    if use_cache:
        cached = _cache_read(key)
        if cached is not None:
            return cached

    results: list[dict] = []
    # Skip SearXNG entirely once the breaker has tripped for this run; gnews
    # below still carries every query, so coverage is preserved.
    if _searxng is not None and not _searxng_tripped[0]:
        _pace()
        try:
            results = _searxng(query, limit=limit, base_url=config.SEARXNG_URL,
                               time_range=time_range, language=language) or []
        except Exception as e:  # noqa: BLE001
            log.warning("searxng failed for %r: %s", query[:50], type(e).__name__)
            results = []
        with _state_lock:
            if results:
                _searxng_fails[0] = 0
                _searxng_tripped[0] = False  # any success re-arms the breaker
            else:
                _searxng_fails[0] += 1
                if _searxng_fails[0] >= _SEARXNG_TRIP:
                    _searxng_tripped[0] = True
                    log.warning("searxng breaker tripped after %d consecutive empties; "
                                "skipping SearXNG for the rest of this run", _searxng_fails[0])

    # Google News RSS is the reliable backbone: always merge it in (it survives
    # the datacenter-IP throttling that suspends SearXNG's web engines). Thread
    # time_range through, but tolerate a patched/older _gnews without it.
    merged = _normalize(results) + _normalize(
        _call_gnews(query, limit, language, time_range))

    # Dedup by url, preserve order (SearXNG first, then news).
    seen: set[str] = set()
    norm: list[dict] = []
    for r in merged:
        if r["url"] in seen:
            continue
        seen.add(r["url"])
        norm.append(r)

    if not norm:
        norm = _normalize(_serper(query, limit))
    if use_cache:
        _cache_write(key, norm)
    return norm
