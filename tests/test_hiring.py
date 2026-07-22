"""Offline tests for the hiring signal detector.

No live network, no live LLM: ``search_fn`` is a fake returning canned results
and the LLM fallback is monkeypatched / disabled so extraction is rule-based.
"""

from __future__ import annotations

import pytest

from prospector.icp import default_icp
from prospector.signals import hiring
from prospector.signals.hiring import HiringDetector, detector, extract_hiring


# ---------------------------------------------------------------------------
# extract_hiring (pure rule-based extraction)
# ---------------------------------------------------------------------------

def test_extract_company_and_role_is_hiring():
    info = extract_hiring(
        "Acme RE is hiring a Head of Sales in Riyadh",
        "Acme RE is growing its commercial team.",
    )
    assert info is not None
    assert info["company"] == "Acme RE"
    assert info["role"] == "Head of Sales"


def test_extract_now_hiring():
    info = extract_hiring(
        "Falcon Properties is now hiring an Account Executive",
        "Join our team in Jeddah.",
    )
    assert info is not None
    assert info["company"] == "Falcon Properties"
    assert info["role"] == "Account Executive"


def test_extract_careers_at_company():
    info = extract_hiring(
        "Careers at Tatweer Group",
        "We're looking for a Marketing Manager to join the team.",
    )
    assert info is not None
    assert info["company"] == "Tatweer Group"
    # role comes from the snippet ("looking for a Marketing Manager")
    assert info["role"] == "Marketing Manager"


def test_extract_company_without_role_is_ok():
    info = extract_hiring(
        "Nara Developments is hiring",
        "Multiple openings available.",
    )
    assert info is not None
    assert info["company"] == "Nara Developments"
    assert info["role"] is None


def test_extract_skips_when_no_company():
    # Generic page with no resolvable entity -> skip (never fabricate).
    assert extract_hiring("We're hiring!", "Apply now for open positions.") is None
    assert extract_hiring("", "") is None
    assert extract_hiring("Now hiring", "Great opportunities await.") is None


def test_role_does_not_leak_location():
    info = extract_hiring(
        "Meridian Realty is hiring a Sales Director in Dubai UAE",
        "",
    )
    assert info is not None
    assert info["company"] == "Meridian Realty"
    assert info["role"] == "Sales Director"


# ---------------------------------------------------------------------------
# Query construction
# ---------------------------------------------------------------------------

def test_queries_respect_cap_and_phrases():
    icp = default_icp(
        industries=["real estate", "proptech", "construction"],
        geos=["Saudi Arabia"],
        keywords=["CRM", "leasing"],
    )
    queries = HiringDetector()._queries(icp)
    assert 0 < len(queries) <= 8
    joined = " ".join(queries).lower()
    assert "is hiring" in joined
    assert "now hiring" in joined
    assert "linkedin.com/jobs" in joined
    # geo woven in
    assert "saudi arabia" in joined


def test_queries_with_empty_icp_do_not_crash():
    queries = HiringDetector()._queries(default_icp())
    assert isinstance(queries, list)
    assert len(queries) <= 8


# ---------------------------------------------------------------------------
# detect() with a fake search_fn (fully offline)
# ---------------------------------------------------------------------------

def _fake_search_factory(calls):
    canned = [
        {
            "url": "https://example.com/acme-jobs",
            "title": "Acme RE is hiring a Head of Sales in Riyadh",
            "description": "Acme RE is expanding its commercial team in Saudi Arabia.",
        },
        {
            "url": "https://linkedin.com/jobs/falcon-ae",
            "title": "Falcon Properties is now hiring an Account Executive",
            "description": "Join our team in Jeddah.",
        },
        {
            # No resolvable company -> must be skipped, not fabricated.
            "url": "https://jobs.example.org/generic",
            "title": "We're hiring!",
            "description": "Apply now for multiple open positions.",
        },
    ]

    def fake_search(query, *, limit=10, time_range=None, language=None):
        calls.append({"query": query, "limit": limit, "time_range": time_range})
        return canned

    return fake_search


def test_detect_extracts_and_skips(monkeypatch):
    # Ensure the LLM is never invoked in this offline test.
    def _boom(*a, **k):
        raise AssertionError("LLM must not be called in offline test")

    monkeypatch.setattr(hiring.llm, "json_complete", _boom)
    monkeypatch.setattr(hiring.config, "have_llm", lambda: False)
    # Force the regex heuristic path in smart_extract (no LLM, fully offline).
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)

    calls: list = []
    fake_search = _fake_search_factory(calls)
    icp = default_icp(industries=["real estate"], geos=["Saudi Arabia"])

    signals = detector.detect(icp, search_fn=fake_search, limit=20)

    # The two posts with a company resolve; the generic one is skipped.
    companies = {s.company_name for s in signals}
    assert "Acme RE" in companies
    assert "Falcon Properties" in companies
    assert len(signals) == 2  # generic "We're hiring!" dropped

    # search_fn was invoked with monthly recency.
    assert calls, "search_fn should have been called"
    assert all(c["time_range"] == "month" for c in calls)
    assert len(calls) <= 8

    # Signal shape contract.
    acme = next(s for s in signals if s.company_name == "Acme RE")
    assert acme.kind == "hiring"
    assert acme.source == "searxng:hiring"
    assert acme.url == "https://example.com/acme-jobs"
    assert "Head of Sales" in (acme.summary or "")
    # default strength for hiring kind.
    assert acme.effective_strength() == pytest.approx(0.70)


def test_detect_dedups_same_company_and_url(monkeypatch):
    monkeypatch.setattr(hiring.config, "have_llm", lambda: False)
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)

    dup = {
        "url": "https://example.com/acme-jobs",
        "title": "Acme RE is hiring a Head of Sales",
        "description": "",
    }

    def fake_search(query, *, limit=10, time_range=None, language=None):
        return [dup, dup]

    icp = default_icp(industries=["real estate"])
    signals = detector.detect(icp, search_fn=fake_search, limit=20)
    # Same (company, url) collapses to one even across queries.
    assert len(signals) == 1


def test_detect_respects_limit(monkeypatch):
    monkeypatch.setattr(hiring.config, "have_llm", lambda: False)
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)

    many = [
        {
            "url": f"https://example.com/job-{i}",
            "title": f"Company{i} is hiring a Manager",
            "description": "",
        }
        for i in range(50)
    ]

    def fake_search(query, *, limit=10, time_range=None, language=None):
        return many

    icp = default_icp(industries=["real estate"])
    signals = detector.detect(icp, search_fn=fake_search, limit=5)
    assert len(signals) == 5


def test_detect_survives_search_exception(monkeypatch):
    monkeypatch.setattr(hiring.config, "have_llm", lambda: False)
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)

    def boom_search(query, *, limit=10, time_range=None, language=None):
        raise RuntimeError("backend down")

    icp = default_icp(industries=["real estate"])
    # Must not raise; just returns no signals.
    assert detector.detect(icp, search_fn=boom_search, limit=10) == []


def test_llm_fallback_used_when_rules_fail(monkeypatch):
    # A title the regex cannot parse, but the per-result (faked) LLM helper can.
    # Force smart_extract onto the heuristic path; inside it, the regex fails and
    # the heuristic's own guarded _extract_with_llm resolves the company.
    monkeypatch.setattr(hiring.config, "have_llm", lambda: True)
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)

    def fake_json_complete(prompt, **kw):
        return {"company": "Zephyr Holding", "role": "Data Analyst"}

    monkeypatch.setattr(hiring.llm, "json_complete", fake_json_complete)

    def fake_search(query, *, limit=10, time_range=None, language=None):
        return [{
            "url": "https://example.com/z",
            "title": "Great opportunity for ambitious professionals",
            "description": "Several roles open this quarter.",
        }]

    icp = default_icp(industries=["fintech"])
    signals = detector.detect(icp, search_fn=fake_search, limit=10)
    assert len(signals) == 1
    assert signals[0].company_name == "Zephyr Holding"
    assert "Data Analyst" in (signals[0].summary or "")


# ---------------------------------------------------------------------------
# detect() with the shared LLM-first extractor (extract.smart_extract)
# ---------------------------------------------------------------------------

def test_detect_llm_path_builds_signals(monkeypatch):
    """When extract.llm_extract returns clean entities, detect() must build
    Signals straight from them (no regex), mapping fields per the contract.

    Note real SERP text the regex would mangle into junk like
    "Arkan is a funded company having..." is here cleanly resolved by the LLM.
    """
    clean = [
        {
            "url": "https://news.example/arkan",
            "title": "Dar Al Arkan ramps up hiring",
            "company": "Dar Al Arkan",
            "person": "Sara Al Otaibi",
            "person_title": "Head of Talent",
            "summary": "Hiring for a Senior Project Manager in Riyadh.",
            "date": "2026-05-30",
        },
        {
            "url": "https://news.example/roshn",
            "title": "ROSHN expands recruitment",
            "company": "ROSHN",
            "person": None,
            "person_title": None,
            "summary": "Now hiring multiple sales roles across the Kingdom.",
            "date": None,
        },
    ]
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: clean)

    def fake_search(query, *, limit=10, time_range=None, language=None):
        # The raw SERP noise the LLM cleans up; regex would emit junk from it.
        return [{
            "url": "https://news.example/arkan",
            "title": "Arkan is a funded company having open positions blah",
            "description": "noise noise noise apply now positions available",
        }]

    icp = default_icp(industries=["real estate"], geos=["Saudi Arabia"])
    signals = detector.detect(icp, search_fn=fake_search, limit=20)

    assert len(signals) == 2
    by_company = {s.company_name: s for s in signals}
    assert set(by_company) == {"Dar Al Arkan", "ROSHN"}

    dar = by_company["Dar Al Arkan"]
    assert dar.kind == "hiring"
    assert dar.source == "searxng:hiring"
    assert dar.url == "https://news.example/arkan"
    assert dar.title == "Dar Al Arkan ramps up hiring"
    assert "Senior Project Manager" in (dar.summary or "")
    assert dar.signal_date == "2026-05-30"  # parsed from the entity date
    assert dar.effective_strength() == pytest.approx(0.70)

    roshn = by_company["ROSHN"]
    assert roshn.signal_date is None  # no date -> stays None (never fabricate)
    assert "hiring" in (roshn.summary or "").lower()


def test_detect_llm_irrelevant_yields_no_signals(monkeypatch):
    """An empty (all-irrelevant) LLM result set yields zero signals, even when
    the raw SERP looked like it might contain a hiring post."""
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: [])

    def fake_search(query, *, limit=10, time_range=None, language=None):
        return [{
            "url": "https://dir.example/listicle",
            "title": "Top 50 companies hiring in 2026",
            "description": "A directory listicle, not a real hiring event.",
        }]

    icp = default_icp(industries=["real estate"])
    signals = detector.detect(icp, search_fn=fake_search, limit=20)
    assert signals == []


def test_detect_llm_path_dedups_company_url(monkeypatch):
    """Two clean entities with the same (company, url) collapse to one Signal."""
    ent = {
        "url": "https://news.example/dup",
        "title": "Dar Al Arkan hiring",
        "company": "Dar Al Arkan",
        "person": None,
        "person_title": None,
        "summary": "Hiring for a Leasing Manager.",
        "date": None,
    }
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: [ent, dict(ent)])

    def fake_search(query, *, limit=10, time_range=None, language=None):
        return [{"url": "https://news.example/dup", "title": "x", "description": "y"}]

    icp = default_icp(industries=["real estate"])
    signals = detector.detect(icp, search_fn=fake_search, limit=20)
    assert len(signals) == 1
    assert signals[0].company_name == "Dar Al Arkan"
