"""Regression tests for confirmed review findings in prospector/search.py.

FIX 1: _gnews threads time_range -> Google News "when:" operator.
FIX 2: malformed PROSPECTOR_SEARCH_TTL / PROSPECTOR_SEARCH_MIN_INTERVAL must not crash import.
FIX 3: SearXNG consecutive-failure circuit breaker trips and skips SearXNG for
       the rest of the run while gnews still returns.

All offline (monkeypatch only, no network).
"""

import importlib

import prospector.search as gsearch


# --- FIX 1: gnews honors time_range -----------------------------------------

def test_gnews_appends_when_30d_for_month(monkeypatch):
    """time_range='month' appends 'when:30d' to the Google News query."""
    captured = {}

    class _Resp:
        status_code = 200
        text = "<?xml version='1.0'?><rss version='2.0'><channel></channel></rss>"

    def fake_get(url, *a, **k):
        captured["url"] = url
        return _Resp()

    monkeypatch.setattr(gsearch.httpx, "get", fake_get)
    gsearch._gnews("acme funding", 5, time_range="month")
    assert "when%3A30d" in captured["url"] or "when:30d" in captured["url"]


def test_gnews_when_mapping_all_ranges(monkeypatch):
    """day/week/month/year map to 1d/7d/30d/1y; None => no when: operator."""
    captured = {}

    class _Resp:
        status_code = 200
        text = "<?xml version='1.0'?><rss version='2.0'><channel></channel></rss>"

    monkeypatch.setattr(gsearch.httpx, "get",
                        lambda url, *a, **k: captured.update(url=url) or _Resp())

    cases = {"day": "1d", "week": "7d", "month": "30d", "year": "1y"}
    for tr, expect in cases.items():
        gsearch._gnews("q", 5, time_range=tr)
        u = captured["url"]
        assert (f"when%3A{expect}" in u) or (f"when:{expect}" in u), (tr, u)

    gsearch._gnews("q", 5, time_range=None)
    assert "when" not in captured["url"].lower()


def test_search_threads_time_range_into_gnews(monkeypatch, tmp_path):
    """search() forwards its time_range down to _gnews."""
    monkeypatch.setattr(gsearch, "_CACHE_DIR", tmp_path / "tr")
    monkeypatch.setattr(gsearch, "_pace", lambda: None)
    monkeypatch.setattr(gsearch, "_searxng", lambda q, **k: [])
    monkeypatch.setattr(gsearch, "_serper", lambda q, n: [])
    gsearch._searxng_breaker_reset()
    seen = {}

    def fake_gnews(q, n, language=None, time_range=None):
        seen["time_range"] = time_range
        return [{"url": "https://news.x/a", "title": "t", "description": "d"}]

    monkeypatch.setattr(gsearch, "_gnews", fake_gnews)
    gsearch.search("buying signal", limit=5, time_range="week", use_cache=False)
    assert seen["time_range"] == "week"


def test_legacy_gnews_without_time_range_still_called(monkeypatch, tmp_path):
    """A patched _gnews lacking time_range (old signature) must still be invoked."""
    monkeypatch.setattr(gsearch, "_CACHE_DIR", tmp_path / "legacy")
    monkeypatch.setattr(gsearch, "_pace", lambda: None)
    monkeypatch.setattr(gsearch, "_searxng", lambda q, **k: [])
    monkeypatch.setattr(gsearch, "_serper", lambda q, n: [])
    gsearch._searxng_breaker_reset()
    calls = {"n": 0}

    # Legacy signature: no time_range param at all.
    def legacy_gnews(q, n, language=None):
        calls["n"] += 1
        return [{"url": "https://legacy/a", "title": "t", "description": "d"}]

    monkeypatch.setattr(gsearch, "_gnews", legacy_gnews)
    out = gsearch.search("q", limit=5, time_range="month", use_cache=False)
    assert calls["n"] == 1
    assert out and out[0]["url"] == "https://legacy/a"


# --- FIX 2: malformed env vars must not crash import ------------------------

def test_bad_ttl_does_not_crash_reload(monkeypatch):
    """A garbage PROSPECTOR_SEARCH_TTL falls back to the documented default on reload."""
    monkeypatch.setenv("PROSPECTOR_SEARCH_TTL", "not-a-number")
    monkeypatch.setenv("PROSPECTOR_SEARCH_MIN_INTERVAL", "also-bad")
    mod = importlib.reload(gsearch)
    try:
        assert mod._CACHE_TTL == 6 * 3600
        assert mod._MIN_INTERVAL == 1.0
    finally:
        # restore a clean module for the rest of the suite
        monkeypatch.delenv("PROSPECTOR_SEARCH_TTL", raising=False)
        monkeypatch.delenv("PROSPECTOR_SEARCH_MIN_INTERVAL", raising=False)
        importlib.reload(gsearch)


def test_env_num_helper_parses_and_falls_back(monkeypatch):
    monkeypatch.setenv("PROSPECTOR_X_TTL", "120")
    assert gsearch._env_num("PROSPECTOR_X_TTL", 999, int) == 120
    monkeypatch.setenv("PROSPECTOR_X_TTL", "garbage")
    assert gsearch._env_num("PROSPECTOR_X_TTL", 999, int) == 999
    monkeypatch.delenv("PROSPECTOR_X_TTL", raising=False)
    assert gsearch._env_num("PROSPECTOR_X_TTL", 7, int) == 7  # unset => default


# --- FIX 3: SearXNG circuit breaker -----------------------------------------

def test_breaker_trips_after_n_failures_and_skips_searxng(monkeypatch, tmp_path):
    """After PROSPECTOR_SEARXNG_TRIP empties, _searxng is no longer called; gnews stays."""
    monkeypatch.setattr(gsearch, "_CACHE_DIR", tmp_path / "br")
    monkeypatch.setattr(gsearch, "_pace", lambda: None)
    monkeypatch.setattr(gsearch, "_serper", lambda q, n: [])
    monkeypatch.setattr(gsearch, "_SEARXNG_TRIP", 3)
    gsearch._searxng_breaker_reset()

    searx_calls = {"n": 0}

    def failing_searxng(q, **k):
        searx_calls["n"] += 1
        return []  # empty == failure

    monkeypatch.setattr(gsearch, "_searxng", failing_searxng)
    monkeypatch.setattr(
        gsearch, "_gnews",
        lambda q, n, language=None, time_range=None: [
            {"url": "https://news/a", "title": "t", "description": "d"}
        ],
    )

    # 3 distinct queries (distinct cache keys) -> 3 consecutive empties -> trip.
    for i in range(3):
        out = gsearch.search(f"q{i}", limit=5, use_cache=False)
        assert out and out[0]["url"] == "https://news/a"  # gnews always carries
    assert searx_calls["n"] == 3
    assert gsearch._searxng_tripped[0] is True

    # Further queries must NOT call SearXNG, but gnews still returns.
    out = gsearch.search("q-after", limit=5, use_cache=False)
    assert searx_calls["n"] == 3  # unchanged: SearXNG skipped
    assert out and out[0]["url"] == "https://news/a"

    gsearch._searxng_breaker_reset()


def test_breaker_resets_on_success(monkeypatch, tmp_path):
    """A SearXNG success re-arms the counter so it never trips on intermittent flakes."""
    monkeypatch.setattr(gsearch, "_CACHE_DIR", tmp_path / "br2")
    monkeypatch.setattr(gsearch, "_pace", lambda: None)
    monkeypatch.setattr(gsearch, "_serper", lambda q, n: [])
    monkeypatch.setattr(gsearch, "_SEARXNG_TRIP", 3)
    monkeypatch.setattr(
        gsearch, "_gnews",
        lambda q, n, language=None, time_range=None: [],
    )
    gsearch._searxng_breaker_reset()

    state = {"empty": True}

    def flaky_searxng(q, **k):
        if state["empty"]:
            return []
        return [{"url": "https://x/ok", "title": "t", "content": "c"}]

    monkeypatch.setattr(gsearch, "_searxng", flaky_searxng)

    gsearch.search("a", limit=5, use_cache=False)  # fail 1
    gsearch.search("b", limit=5, use_cache=False)  # fail 2
    assert gsearch._searxng_fails[0] == 2
    state["empty"] = False
    gsearch.search("c", limit=5, use_cache=False)  # success -> reset
    assert gsearch._searxng_fails[0] == 0
    assert gsearch._searxng_tripped[0] is False
    gsearch._searxng_breaker_reset()


def test_trip_threshold_env_default_is_three():
    assert gsearch._SEARXNG_TRIP == 3
