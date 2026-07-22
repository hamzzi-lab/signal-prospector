"""Offline tests for the social engagement detector.

No live network, no live LLM. We drive the real scrapekit ``news.harvest`` with
``hydrate=False`` (so the SERP snippet becomes the post text and no fetch_fn /
hydrator network is touched) and an injected fake ``search_fn`` returning canned
LinkedIn / X URLs. A second path monkeypatches ``news.harvest`` directly to
control post authorship and assert org/person/None mapping.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prospector.signals import social  # noqa: E402
from prospector.signals.base import Signal  # noqa: E402


# --------------------------------------------------------------------------
# Fake free search backend (no network). Maps each dork to canned SERP rows.
# --------------------------------------------------------------------------
def make_search_fn(rows_by_query=None, default_rows=None):
    rows_by_query = rows_by_query or {}
    default_rows = default_rows if default_rows is not None else []
    calls: list[str] = []

    def search_fn(query, *, limit=10, time_range=None, language=None):
        calls.append(query)
        return rows_by_query.get(query, default_rows)[:limit]

    search_fn.calls = calls  # type: ignore[attr-defined]
    return search_fn


def _icp(**over):
    base = {
        "keywords": ["proptech", "real estate crm"],
        "industries": ["real estate"],
        "competitors": ["Bayut"],
        "languages": ["en"],
    }
    base.update(over)
    return base


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
def test_detects_topic_and_competitor_signals_offline():
    # Topic dorks (no competitor name) yield a LinkedIn URL; competitor dorks
    # (containing "Bayut") yield a distinct X URL. The engine dedups URLs across
    # subjects, so distinct URLs keep both kinds alive. hydrate=False = free path.
    topic_row = {
        "url": "https://www.linkedin.com/posts/acme_proptech-launch-activity-123",
        "title": "Acme launches proptech suite",
        "description": "We just shipped our new proptech crm for real estate teams.",
    }
    comp_row = {
        "url": "https://x.com/someuser/status/456",
        "title": "Bayut news",
        "description": "Big update from Bayut this week in the market.",
    }

    def search_fn(query, *, limit=10, time_range=None, language=None):
        return [comp_row] if "Bayut" in query else [topic_row]

    sigs = social.detector.detect(_icp(), search_fn=search_fn, limit=5)

    assert sigs, "expected at least one signal"
    assert all(isinstance(s, Signal) for s in sigs)
    # Every signal must have a usable kind and a source URL (no fabrication).
    for s in sigs:
        assert s.kind in {"post_engagement", "competitor_engagement"}
        assert s.url
        assert s.source and s.source.startswith("social:")

    kinds = {s.kind for s in sigs}
    assert "post_engagement" in kinds
    assert "competitor_engagement" in kinds


def test_competitor_keyword_maps_to_competitor_engagement():
    # The competitor dork is `site:...x.com "Bayut"` etc. Return a URL ONLY for
    # competitor-mentioning queries so we can assert the kind mapping precisely.
    def search_fn(query, *, limit=10, time_range=None, language=None):
        if "Bayut" in query:
            return [{
                "url": "https://x.com/acme/status/999",
                "title": "Bayut",
                "description": "Engaging with Bayut content today.",
            }]
        return []

    sigs = social.detector.detect(
        _icp(keywords=[], industries=[]),  # competitor-only ICP
        search_fn=search_fn,
        limit=5,
    )

    assert sigs, "expected competitor signals"
    assert all(s.kind == "competitor_engagement" for s in sigs)
    assert all(s.url for s in sigs)


def test_no_keywords_no_competitors_returns_empty():
    search_fn = make_search_fn(default_rows=[{"url": "https://x.com/a/status/1"}])
    sigs = social.detector.detect(
        {"keywords": [], "industries": [], "competitors": []},
        search_fn=search_fn,
    )
    assert sigs == []


def test_unknown_host_is_dropped():
    # platform_of() returns None for non-social hosts -> harvest drops them.
    search_fn = make_search_fn(default_rows=[
        {"url": "https://example.com/blog/proptech", "description": "proptech news"},
    ])
    sigs = social.detector.detect(_icp(competitors=[]), search_fn=search_fn)
    assert sigs == []


def test_org_author_becomes_company_person_becomes_contact(monkeypatch):
    """Map an org-like author to company_name and a person to contact_name,
    leaving the other axis None. Drive via a fake harvest for full control."""
    from scrapekit.social.records import SocialPost

    posts = [
        SocialPost(
            platform="linkedin",
            url="https://www.linkedin.com/posts/roshn_x",
            text="Topic post about proptech",
            author="ROSHN Group",
            matched_subject="topic",
        ),
        SocialPost(
            platform="x",
            url="https://x.com/jane/status/1",
            text="Jane talks about Bayut",
            author="Jane Smith",
            matched_subject="competitor:Bayut",
        ),
        SocialPost(
            platform="reddit",
            url="https://reddit.com/r/x/comments/2",
            text="anon topical post",
            author=None,
            matched_subject="topic",
        ),
    ]

    def fake_harvest(subjects, **kw):
        assert kw.get("hydrate") is False  # free path enforced
        return posts

    import scrapekit.social.news as news
    monkeypatch.setattr(news, "harvest", fake_harvest)

    sigs = social.detector.detect(_icp(), search_fn=lambda *a, **k: [])
    by_url = {s.url: s for s in sigs}

    org_sig = by_url["https://www.linkedin.com/posts/roshn_x"]
    assert org_sig.kind == "post_engagement"
    assert org_sig.company_name == "ROSHN Group"
    assert org_sig.contact_name is None

    person_sig = by_url["https://x.com/jane/status/1"]
    assert person_sig.kind == "competitor_engagement"
    assert person_sig.contact_name == "Jane Smith"
    assert person_sig.company_name is None

    anon_sig = by_url["https://reddit.com/r/x/comments/2"]
    assert anon_sig.company_name is None
    assert anon_sig.contact_name is None


def test_harvest_failure_returns_empty(monkeypatch):
    import scrapekit.social.news as news

    def boom(*a, **k):
        raise RuntimeError("backend exploded")

    monkeypatch.setattr(news, "harvest", boom)
    sigs = social.detector.detect(_icp(), search_fn=lambda *a, **k: [])
    assert sigs == []


def test_scrapekit_import_failure_returns_empty(monkeypatch):
    # Simulate scrapekit.social.news being unimportable.
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "scrapekit.social" or name.startswith("scrapekit.social"):
            raise ImportError("no scrapekit")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    sigs = social.detector.detect(_icp(), search_fn=lambda *a, **k: [])
    assert sigs == []


def test_signal_date_parsed_from_posted_at(monkeypatch):
    from scrapekit.social.records import SocialPost

    posts = [SocialPost(
        platform="x",
        url="https://x.com/a/status/77",
        text="recent proptech post",
        posted_at="2026-05-20",
        matched_subject="topic",
    )]
    import scrapekit.social.news as news
    monkeypatch.setattr(news, "harvest", lambda subjects, **kw: posts)

    sigs = social.detector.detect(_icp(), search_fn=lambda *a, **k: [])
    assert sigs[0].signal_date == "2026-05-20"


def test_module_level_detector_contract():
    assert social.detector.name == "social"
    assert social.detector.kind == "post_engagement"
    assert hasattr(social.detector, "detect")
