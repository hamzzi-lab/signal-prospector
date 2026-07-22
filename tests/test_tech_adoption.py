"""tech_adoption detector (P3.2): a company adopting/evaluating a tool is a
buying-intent signal. KIND_STRENGTH already defines tech_adoption (0.65) but no
detector populated it. Free-first SearXNG discovery + never-fabricate extraction.
"""

from __future__ import annotations

import pytest

from prospector.signals import tech_adoption as ta


@pytest.fixture
def icp():
    return {"industries": ["real estate"], "geos": ["Saudi Arabia"],
            "keywords": ["CRM", "ERP"], "competitors": [], "seed_companies": []}


@pytest.mark.parametrize("title,expected", [
    ("Acme Developments adopts Salesforce CRM", "Acme Developments"),
    ("ROSHN selects Oracle for its ERP", "ROSHN"),
    ("Dar Al Arkan migrates to SAP", "Dar Al Arkan"),
])
def test_extract_company_positive(title, expected):
    assert ta.extract_company(title, None) == expected


@pytest.mark.parametrize("title", [
    "The best CRM tools of 2026",
    "How to choose an ERP",
    "10 companies using Salesforce",
    "The startup that adopted Slack early",      # pre-verb blocker 'that'
    "Why it adopted the new tool",               # pre-verb blocker 'it'
])
def test_extract_company_skips_junk(title):
    assert ta.extract_company(title, None) is None


def test_extract_company_strips_leading_clause():
    # a leading subordinate clause must be dropped, keeping only the real company
    assert ta.extract_company(
        "As Saudi proptech booms, Riyadh Holding migrates to AWS", None
    ) == "Riyadh Holding"


def test_detector_module_attributes():
    assert ta.detector.name == "tech_adoption"
    assert ta.detector.kind == "tech_adoption"


def test_registry_loads_tech_adoption():
    from prospector.signals import registry
    names = [getattr(d, "name", "") for d in registry.ALL_DETECTORS]
    assert "tech_adoption" in names


def test_detect_returns_signals(icp, monkeypatch):
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    results = [{"url": "https://n/1", "title": "Acme Developments adopts Salesforce CRM",
                "description": "Acme rolled out the platform in Riyadh."}]
    sigs = ta.detector.detect(icp, search_fn=lambda *a, **k: results, limit=10)
    assert sigs
    assert sigs[0].kind == "tech_adoption"
    assert sigs[0].company_name == "Acme Developments"


def test_kind_desc_has_tech_adoption():
    from prospector.signals import extract
    assert "tech_adoption" in extract._KIND_DESC
