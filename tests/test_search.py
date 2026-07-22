"""Search resilience: caching + pacing + gnews merge + normalization. Offline."""

import prospector.search as gsearch


def test_normalize_shapes():
    raw = [{"link": "https://a.com", "title": "A", "snippet": "sa"},
           {"url": "https://b.com", "content": "cb"},
           {"title": "no url"}, "junk", None]
    out = gsearch._normalize(raw)
    assert [r["url"] for r in out] == ["https://a.com", "https://b.com"]
    assert out[0]["description"] == "sa"
    assert out[1]["description"] == "cb"


def test_cache_roundtrip_and_empty_not_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(gsearch, "_CACHE_DIR", tmp_path / "sc")
    monkeypatch.setattr(gsearch, "_pace", lambda: None)
    monkeypatch.setattr(gsearch, "_gnews", lambda q, n, language=None: [])  # no network
    calls = {"n": 0}

    def fake_searxng(q, **k):
        calls["n"] += 1
        return [{"url": "https://x.com/1", "title": "hit", "content": "snippet"}]

    monkeypatch.setattr(gsearch, "_searxng", fake_searxng)

    r1 = gsearch.search("query one", limit=5)
    assert len(r1) == 1 and calls["n"] == 1
    r2 = gsearch.search("query one", limit=5)  # served from cache
    assert r2 == r1 and calls["n"] == 1

    monkeypatch.setattr(gsearch, "_searxng", lambda q, **k: [])
    monkeypatch.setattr(gsearch, "_serper", lambda q, n: [])
    assert gsearch.search("empty query", limit=5) == []
    assert gsearch.search("empty query", limit=5) == []  # retries, no crash, no cache


def test_gnews_merge_and_dedup(monkeypatch, tmp_path):
    monkeypatch.setattr(gsearch, "_CACHE_DIR", tmp_path / "sc3")
    monkeypatch.setattr(gsearch, "_pace", lambda: None)
    monkeypatch.setattr(gsearch, "_searxng", lambda q, **k: [{"url": "https://dup.com", "title": "from searx", "content": "x"}])
    monkeypatch.setattr(gsearch, "_gnews", lambda q, n, language=None: [
        {"url": "https://dup.com", "title": "from gnews dup", "description": "y"},   # dedup vs searxng
        {"url": "https://news.com/a", "title": "fresh news", "description": "z (Reuters, Tue, 19 May 2026)"},
    ])
    out = gsearch.search("merge query", limit=5)
    urls = [r["url"] for r in out]
    assert urls == ["https://dup.com", "https://news.com/a"]  # searxng first, news appended, dup collapsed


def test_serper_fallback_when_all_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(gsearch, "_CACHE_DIR", tmp_path / "sc2")
    monkeypatch.setattr(gsearch, "_pace", lambda: None)
    monkeypatch.setattr(gsearch, "_searxng", lambda q, **k: [])
    monkeypatch.setattr(gsearch, "_gnews", lambda q, n, language=None: [])
    monkeypatch.setattr(gsearch, "_serper", lambda q, n: [{"url": "https://s.com", "title": "via serper", "description": "d"}])
    out = gsearch.search("fallback query", limit=5)
    assert out and out[0]["url"] == "https://s.com"


def test_gnews_parses_rss(monkeypatch):
    """_gnews parses a canned RSS feed without network."""
    rss = """<?xml version="1.0"?><rss version="2.0"><channel>
      <item><title>Dar Al Arkan mandates banks for USD sukuk</title>
        <link>https://news.example/dar-sukuk</link>
        <pubDate>Sun, 17 May 2026 10:00:00 GMT</pubDate>
        <source url="https://zawya.com">ZAWYA</source>
        <description>Saudi developer taps banks.</description></item>
    </channel></rss>"""

    class _Resp:
        status_code = 200
        text = rss

    monkeypatch.setattr(gsearch.httpx, "get", lambda *a, **k: _Resp())
    out = gsearch._gnews("dar al arkan sukuk", 5)
    assert out and out[0]["url"] == "https://news.example/dar-sukuk"
    assert "ZAWYA" in out[0]["description"] and "2026" in out[0]["description"]


def test_gnews_disabled(monkeypatch):
    monkeypatch.setattr(gsearch, "_GNEWS_ENABLED", False)
    assert gsearch._gnews("anything", 5) == []
