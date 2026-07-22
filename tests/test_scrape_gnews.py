"""Google News RSS URL resolution (P3.4 enabler).

Signals discovered through the Google News RSS backbone carry opaque
``news.google.com/rss/articles/CBMi...`` wrapper URLs, not the article URL.
Fetching the wrapper returns a consent/interstitial page, so deep-extraction
gets no real article text. ``resolve_gnews_url`` recovers the source URL for
free via Google's batchexecute endpoint, and ``fetch_text`` uses it transparently.

Everything is FAIL-SOFT: a non-GNews URL passes through, and any network/format
failure returns None so the caller falls back to the wrapper (no fabrication).
The brittle response parsing is unit-tested against a real captured payload.
"""

from __future__ import annotations

from prospector import scrape

# A real batchexecute response captured live (2026-06-02) for a GNews article.
_REAL_BATCHEXECUTE = (
    ")]}'\n\n"
    '[["wrb.fr","Fbv4je","[\\"garturlres\\",\\"https://disruptafrica.com/2026/05/21/'
    'egyptian-prop-tech-startup-byit-expands-into-uae/\\",1]",null,null,null,"generic"],'
    '["di",11],["af.httprm",10,"-3929450265009684068",3]]'
)


def test_parse_batchexecute_url_extracts_real_article():
    url = scrape._parse_batchexecute_url(_REAL_BATCHEXECUTE)
    assert url == ("https://disruptafrica.com/2026/05/21/"
                   "egyptian-prop-tech-startup-byit-expands-into-uae/")


def test_parse_batchexecute_url_returns_none_on_garbage():
    assert scrape._parse_batchexecute_url(")]}'\n\n[[\"di\",11]]") is None
    assert scrape._parse_batchexecute_url("not json at all") is None
    assert scrape._parse_batchexecute_url("") is None


def test_is_gnews_url():
    assert scrape._is_gnews_url("https://news.google.com/rss/articles/CBMiABC?oc=5")
    assert not scrape._is_gnews_url("https://disruptafrica.com/article")
    assert not scrape._is_gnews_url("https://news.google.com/topics/foo")
    assert not scrape._is_gnews_url(None)


def test_resolve_gnews_url_passthrough_for_non_gnews():
    # a real article URL is not a wrapper -> nothing to resolve
    assert scrape.resolve_gnews_url("https://disruptafrica.com/x") is None


def test_resolve_gnews_url_failsoft_on_network_error(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr(scrape.httpx, "Client", boom)
    # a GNews URL that cannot be resolved must return None, never raise
    out = scrape.resolve_gnews_url("https://news.google.com/rss/articles/CBMiABC?oc=5")
    assert out is None


def test_fetch_text_resolves_gnews_then_fetches_real_url(monkeypatch):
    gnews = "https://news.google.com/rss/articles/CBMiZZZ?oc=5"
    real = "https://disruptafrica.com/2026/05/21/byit-uae/"
    seen = {}

    monkeypatch.setattr(scrape, "resolve_gnews_url", lambda u: real)

    def fake_fetch_html(url, **k):
        seen["fetched"] = url
        return "<html><body><article>Byit expanded into the UAE with a new office.</article></body></html>"

    monkeypatch.setattr(scrape, "fetch_html", fake_fetch_html)
    text = scrape.fetch_text(gnews)
    assert seen["fetched"] == real        # fetched the resolved article, not the wrapper
    assert text and "Byit" in text


def test_fetch_text_non_gnews_unaffected(monkeypatch):
    seen = {}
    monkeypatch.setattr(scrape, "fetch_html", lambda url, **k: (seen.update(u=url),
                        "<html><body><article>plain article body here</article></body></html>")[1])
    # resolve should not even be consulted for a normal URL; ensure no rewrite
    text = scrape.fetch_text("https://example.com/post")
    assert seen["u"] == "https://example.com/post"
    assert text
