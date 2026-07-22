"""Offline tests for the generic news / expansion detector.

No live network, no live LLM. We inject a fake ``search_fn`` returning canned
headlines and assert classification (expansion vs news) plus that junk headlines
with no extractable company are skipped (never fabricated).
"""

from __future__ import annotations

import prospector.signals.news as news_mod
from prospector.icp import default_icp
from prospector.signals.news import NewsDetector, detector, extract_company_news


# --- canned search backend --------------------------------------------------
_CANNED = [
    {
        # expansion: "opens new office" -> kind == "expansion"
        "url": "https://news.example.com/acme-riyadh-office",
        "title": "Acme Robotics opens new office in Riyadh",
        "description": "Acme Robotics opens new office in Riyadh to serve GCC clients.",
        "published": "2026-05-20",
    },
    {
        # generic news: "announces" with no expansion keyword -> kind == "news"
        "url": "https://news.example.com/globex-results",
        "title": "Globex Holdings announces record quarterly results",
        "description": "Globex Holdings announces strong earnings for the quarter.",
        "published": "2026-05-18",
    },
    {
        # junk: no action verb / no extractable company -> skipped entirely
        "url": "https://blog.example.com/how-to-win-sales",
        "title": "How to win at sales in 2026",
        "description": "A generic listicle with no company entity at all.",
    },
]


def _fake_search(query, *, limit=10, time_range=None, language=None):
    # Return the same canned set for every query; the detector dedups by URL.
    assert time_range == "month"  # contract: news detector searches the last month
    return list(_CANNED)


def _icp():
    return default_icp(
        industries=["proptech", "real estate"],
        geos=["Saudi Arabia", "Riyadh", "GCC"],
        keywords=["construction"],
        languages=["en"],
    )


# --- helper extraction ------------------------------------------------------
def test_extract_company_before_verb():
    assert extract_company_news("Acme Robotics launches new warehouse") == "Acme Robotics"
    assert (
        extract_company_news("Saudi Telecom Company announces partnership")
        == "Saudi Telecom Company"
    )


def test_extract_strips_publisher_prefix():
    # leading stopword head ("Breaking") trimmed off
    assert extract_company_news("Breaking: Vision Invest opens new office") == "Vision Invest"


def test_extract_none_when_no_entity():
    assert extract_company_news("How to win at sales in 2026") is None
    assert extract_company_news("") is None
    assert extract_company_news(None) is None


def test_extract_falls_back_to_summary():
    # title has no verb, summary does
    assert (
        extract_company_news("Quarterly roundup", "Nova Systems expands into Dubai")
        == "Nova Systems"
    )


# --- end-to-end detect (heuristic / offline path) ---------------------------
def _force_heuristic(monkeypatch):
    """Force smart_extract to fall back to the regex heuristic (no LLM/network)."""
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)


def test_detect_classifies_and_skips_junk(monkeypatch):
    _force_heuristic(monkeypatch)
    sigs = detector.detect(_icp(), search_fn=_fake_search, limit=20)

    # exactly two signals: the junk headline is skipped (no company extracted)
    assert len(sigs) == 2
    by_company = {s.company_name: s for s in sigs}
    assert set(by_company) == {"Acme Robotics", "Globex Holdings"}

    expansion = by_company["Acme Robotics"]
    assert expansion.kind == "expansion"
    assert expansion.source == "searxng:news"
    assert expansion.url == "https://news.example.com/acme-riyadh-office"
    assert expansion.signal_date == "2026-05-20"
    # geo found from the ICP geos list
    assert expansion.company_extra.get("hq_geo") == "Riyadh"

    generic = by_company["Globex Holdings"]
    assert generic.kind == "news"
    assert generic.company_extra.get("hq_geo") is None


def test_detect_dedups_by_url(monkeypatch):
    _force_heuristic(monkeypatch)
    # two queries would return the same canned URLs; result must stay deduped
    sigs = detector.detect(_icp(), search_fn=_fake_search, limit=20)
    urls = [s.url for s in sigs]
    assert len(urls) == len(set(urls))


def test_detect_respects_limit(monkeypatch):
    _force_heuristic(monkeypatch)
    big = [
        {
            "url": f"https://news.example.com/co-{i}",
            "title": f"Company{i} launches new product",
            "description": f"Company{i} launches a thing.",
        }
        for i in range(50)
    ]

    def search_many(query, *, limit=10, time_range=None, language=None):
        return list(big)

    sigs = detector.detect(_icp(), search_fn=search_many, limit=5)
    assert len(sigs) == 5


def test_detect_query_cap():
    captured = []

    def spy(query, *, limit=10, time_range=None, language=None):
        captured.append(query)
        return []

    NewsDetector().detect(_icp(), search_fn=spy, limit=20)
    assert 0 < len(captured) <= news_mod.MAX_QUERIES
    # queries blend ICP context with the news terms
    assert any("launches" in q for q in captured)


def test_detect_search_failure_is_soft():
    def boom(query, *, limit=10, time_range=None, language=None):
        raise RuntimeError("backend down")

    sigs = detector.detect(_icp(), search_fn=boom, limit=20)
    assert sigs == []


def test_detect_empty_icp_still_runs(monkeypatch):
    _force_heuristic(monkeypatch)
    sigs = detector.detect({}, search_fn=_fake_search, limit=20)
    # empty ICP -> bare news-term queries still fire and classify
    assert {s.company_name for s in sigs} == {"Acme Robotics", "Globex Holdings"}


def test_module_detector_is_news_detector():
    assert isinstance(detector, NewsDetector)
    assert detector.name == "news"
    assert detector.kind == "news"


# --- end-to-end detect (LLM path) -------------------------------------------
def test_detect_llm_path_builds_signals(monkeypatch):
    """When llm_extract returns clean entities, the detector builds Signals from
    them directly (no regex), classifying kind and mapping all fields."""
    clean = [
        {
            "url": "https://news.example.com/dar-al-arkan-launch",
            "title": "Dar Al Arkan launches new project in Riyadh",
            "company": "Dar Al Arkan",
            "person": "Ziad El Chaar",
            "person_title": "Vice Chairman",
            "summary": "Dar Al Arkan launches a new residential project in Riyadh.",
            "date": "2026-05-30",
        },
        {
            "url": "https://news.example.com/roshn-results",
            "title": "ROSHN reports record quarterly results",
            "company": "ROSHN",
            "person": None,
            "person_title": None,
            "summary": "ROSHN reports strong earnings for the quarter.",
            "date": "2026-05-28",
        },
    ]
    monkeypatch.setattr(
        "prospector.signals.extract.llm_extract", lambda *a, **k: list(clean)
    )

    sigs = detector.detect(_icp(), search_fn=_fake_search, limit=20)
    by_company = {s.company_name: s for s in sigs}
    assert set(by_company) == {"Dar Al Arkan", "ROSHN"}

    expansion = by_company["Dar Al Arkan"]
    assert expansion.kind == "expansion"  # "launches" / "new project"
    assert expansion.source == "searxng:news"
    assert expansion.url == "https://news.example.com/dar-al-arkan-launch"
    assert expansion.title == "Dar Al Arkan launches new project in Riyadh"
    assert expansion.signal_date == "2026-05-30"
    # geo pulled literally from the ICP geos found in title+summary
    assert expansion.company_extra.get("hq_geo") == "Riyadh"

    generic = by_company["ROSHN"]
    assert generic.kind == "news"  # no expansion term
    assert generic.signal_date == "2026-05-28"
    assert generic.company_extra.get("hq_geo") is None


def test_detect_llm_empty_yields_no_signals(monkeypatch):
    """An irrelevant / empty entity list from the LLM yields zero signals
    (relevance filtering already dropped everything)."""
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: [])

    sigs = detector.detect(_icp(), search_fn=_fake_search, limit=20)
    assert sigs == []


def test_detect_llm_dedups_by_company_and_url(monkeypatch):
    """Duplicate (company, url) entities collapse to a single Signal."""
    dup = [
        {
            "url": "https://news.example.com/same",
            "title": "Vision Invest opens new office",
            "company": "Vision Invest",
            "summary": "Vision Invest opens new office in Riyadh.",
            "date": "2026-05-21",
        },
        {
            "url": "https://news.example.com/same",
            "title": "Vision Invest opens new office",
            "company": "vision invest",  # case-different duplicate
            "summary": "Vision Invest opens new office in Riyadh.",
            "date": "2026-05-21",
        },
    ]
    monkeypatch.setattr(
        "prospector.signals.extract.llm_extract", lambda *a, **k: list(dup)
    )

    sigs = detector.detect(_icp(), search_fn=_fake_search, limit=20)
    assert len(sigs) == 1
    assert sigs[0].company_name == "Vision Invest"
    assert sigs[0].kind == "expansion"
