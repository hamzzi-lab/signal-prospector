"""Offline tests for the funding signal detector.

No live network, no live LLM. We inject a fake ``search_fn`` returning canned
funding headlines and assert the detector extracts companies correctly, skips
junk, and produces well-formed Signals.
"""

from __future__ import annotations

import os

import pytest

from prospector.icp import default_icp
from prospector.signals import funding
from prospector.signals.base import Signal


# --- fake search_fn ---------------------------------------------------------

def make_search_fn(results, *, capture=None):
    """Return a search_fn that yields ``results`` on the first call only.

    Subsequent queries return [] so we don't multiply the same canned hits
    across the (small) query set. ``capture`` (a list) records call kwargs so we
    can assert free-first parameters like time_range.
    """
    calls = {"n": 0}

    def search_fn(query, *, limit=10, time_range=None, language=None):
        if capture is not None:
            capture.append({
                "query": query, "limit": limit,
                "time_range": time_range, "language": language,
            })
        calls["n"] += 1
        return list(results) if calls["n"] == 1 else []

    return search_fn


CANNED = [
    {
        "url": "https://news.example.com/acme-series-a",
        "title": "Acme Proptech raises $20M Series A to expand in Riyadh",
        "description": "Acme Proptech announced on June 1, 2026 it raised funding to grow across Saudi Arabia.",
    },
    {
        "url": "https://news.example.com/zenith-secures",
        "title": "Zenith Living secures $5M to scale real estate platform",
        "description": "The proptech startup secures a seed extension.",
    },
    {
        # Junk: no extractable company before/around a funding verb.
        "url": "https://news.example.com/market-roundup",
        "title": "Weekly market roundup and economic outlook",
        "description": "General commentary with no company that raised anything.",
    },
]


@pytest.fixture
def icp():
    return default_icp(
        industries=["proptech", "real estate"],
        geos=["Saudi Arabia", "Riyadh", "UAE"],
        keywords=["platform"],
    )


# --- extract_company helper -------------------------------------------------

@pytest.mark.parametrize("title,expected", [
    ("Acme Proptech raises $20M Series A to expand in Riyadh", "Acme Proptech"),
    ("Zenith Living secures $5M to scale real estate platform", "Zenith Living"),
    ("BrightHomes closes $12M round led by Sequoia", "BrightHomes"),
    ("Foo Bar lands major investment from PIF", "Foo Bar"),
    ("Breaking: NeoBuild bags $8M seed", "NeoBuild"),
])
def test_extract_company_positive(title, expected):
    assert funding.extract_company(title) == expected


@pytest.mark.parametrize("title", [
    "Weekly market roundup and economic outlook",        # no funding verb
    "the startup raises questions about valuations",      # only a stopword before verb
    "Markets rally as investors return",                  # no funding verb pattern
])
def test_extract_company_skips_junk(title):
    assert funding.extract_company(title) is None


# --- detector.detect --------------------------------------------------------

def test_detect_returns_funding_signals(icp, monkeypatch):
    # Force the offline regex fallback so legacy heuristic assertions hold
    # deterministically (no network, no LLM).
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    capture: list[dict] = []
    search_fn = make_search_fn(CANNED, capture=capture)

    sigs = funding.detector.detect(icp, search_fn=search_fn, limit=20)

    # Two valid headlines -> two signals; the junk one is skipped.
    assert len(sigs) == 2
    assert all(isinstance(s, Signal) for s in sigs)
    assert all(s.kind == "funding" for s in sigs)
    assert all(s.source == "searxng:funding" for s in sigs)

    by_company = {s.company_name: s for s in sigs}
    assert set(by_company) == {"Acme Proptech", "Zenith Living"}

    acme = by_company["Acme Proptech"]
    assert acme.url == "https://news.example.com/acme-series-a"
    assert acme.title.startswith("Acme Proptech raises")
    # Date parsed from the snippet ("June 1, 2026").
    assert acme.signal_date == "2026-06-01"
    # Company extras pulled from ICP matches found in the text.
    assert acme.company_extra["industry"] in {"proptech", "real estate"}
    assert acme.company_extra["hq_geo"] in {"Saudi Arabia", "Riyadh"}

    # The junk headline must not have produced a fabricated company.
    assert "Weekly market roundup and economic outlook" not in {s.title for s in sigs}


def test_detect_uses_month_time_range_and_free_search(icp, monkeypatch):
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    capture: list[dict] = []
    search_fn = make_search_fn(CANNED, capture=capture)
    funding.detector.detect(icp, search_fn=search_fn, limit=20)

    assert capture, "search_fn was never called"
    # Free-first freshness: every call must request the monthly window.
    assert all(c["time_range"] == "month" for c in capture)
    # Query budget stays small per the contract (<= 8).
    assert len(capture) <= 8


def test_detector_module_attributes():
    assert funding.detector.name == "funding"
    assert funding.detector.kind == "funding"
    assert isinstance(funding.detector, funding.FundingDetector)


def test_detect_dedups_same_company_and_url(icp, monkeypatch):
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    dup = [CANNED[0], dict(CANNED[0])]  # identical company + url twice
    search_fn = make_search_fn(dup)
    sigs = funding.detector.detect(icp, search_fn=search_fn, limit=20)
    assert len(sigs) == 1


def test_detect_no_fabrication_when_no_company(icp, monkeypatch):
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    junk_only = [CANNED[2]]
    search_fn = make_search_fn(junk_only)
    sigs = funding.detector.detect(icp, search_fn=search_fn, limit=20)
    assert sigs == []


def test_detect_survives_search_exception(icp):
    def boom(query, *, limit=10, time_range=None, language=None):
        raise RuntimeError("searxng down")

    # Must not raise; just returns no signals.
    sigs = funding.detector.detect(icp, search_fn=boom, limit=20)
    assert sigs == []


def test_llm_path_off_by_default_is_pure_heuristic(icp, monkeypatch):
    """With PROSPECTOR_LLM_EXTRACT unset, no LLM call happens even if a key exists."""
    os.environ.pop("PROSPECTOR_LLM_EXTRACT", None)
    # Force the offline fallback regardless of any configured LLM key.
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)

    called = {"n": 0}

    def fake_json_complete(*a, **k):  # pragma: no cover - must not run
        called["n"] += 1
        return {"company": "ShouldNotBeUsed"}

    import prospector.llm as llm
    monkeypatch.setattr(llm, "json_complete", fake_json_complete)

    search_fn = make_search_fn(CANNED)
    sigs = funding.detector.detect(icp, search_fn=search_fn, limit=20)

    assert called["n"] == 0
    assert {s.company_name for s in sigs} == {"Acme Proptech", "Zenith Living"}


# --- LLM-first path ---------------------------------------------------------

def test_detect_llm_path_builds_signals_from_clean_entities(icp, monkeypatch):
    """When the shared LLM extractor returns clean entities, the detector maps
    them straight into Signals (kind, company, date, ICP extras)."""
    clean = [
        {
            "url": "https://news.example.com/dar-al-arkan-sukuk",
            "title": "Dar Al Arkan prices $600M sukuk to fund Saudi Arabia projects",
            "company": "Dar Al Arkan",
            "person": "Andy Kuhn",
            "person_title": "CFO",
            "summary": "Dar Al Arkan, a real estate developer, raised capital via a sukuk.",
            "date": "2026-05-30",
        },
    ]
    monkeypatch.setattr(
        "prospector.signals.extract.llm_extract", lambda *a, **k: list(clean)
    )

    # The raw search results are irrelevant junk the regex could never parse;
    # only the LLM entities should drive the output.
    search_fn = make_search_fn([
        {"url": "https://news.example.com/dar-al-arkan-sukuk",
         "title": "Some noisy aggregator headline",
         "description": "noise"},
    ])
    sigs = funding.detector.detect(icp, search_fn=search_fn, limit=20)

    assert len(sigs) == 1
    s = sigs[0]
    assert isinstance(s, Signal)
    assert s.kind == "funding"
    assert s.source == "searxng:funding"
    assert s.company_name == "Dar Al Arkan"
    assert s.title == "Dar Al Arkan prices $600M sukuk to fund Saudi Arabia projects"
    assert s.summary == "Dar Al Arkan, a real estate developer, raised capital via a sukuk."
    assert s.url == "https://news.example.com/dar-al-arkan-sukuk"
    assert s.signal_date == "2026-05-30"
    # ICP extras are matched literally from the title+summary blob.
    assert s.company_extra["industry"] == "real estate"
    assert s.company_extra["hq_geo"] == "Saudi Arabia"


def test_detect_llm_path_empty_entities_yields_no_signals(icp, monkeypatch):
    """An irrelevant / empty LLM entity list produces zero signals (no
    fabrication from the noisy raw results)."""
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: [])

    search_fn = make_search_fn(CANNED)
    sigs = funding.detector.detect(icp, search_fn=search_fn, limit=20)
    assert sigs == []


def test_detect_llm_path_dedups_company_and_url(icp, monkeypatch):
    """Two LLM entities with the same company + url collapse to one signal."""
    ent = {
        "url": "https://news.example.com/zenith",
        "title": "Zenith Living secures $5M",
        "company": "Zenith Living",
        "person": None,
        "person_title": None,
        "summary": "Zenith Living raised a seed extension.",
        "date": "2026-05-15",
    }
    monkeypatch.setattr(
        "prospector.signals.extract.llm_extract", lambda *a, **k: [dict(ent), dict(ent)]
    )

    search_fn = make_search_fn([
        {"url": "https://news.example.com/zenith", "title": "x", "description": "y"},
    ])
    sigs = funding.detector.detect(icp, search_fn=search_fn, limit=20)
    assert len(sigs) == 1
    assert sigs[0].company_name == "Zenith Living"


# ---------------------------------------------------------------------------
# Future-date guard: a buying signal is a PAST event. A snippet dateline or an
# LLM-returned date in the future must not be stored (else recency_factor clamps
# the negative age to 0 and the non-event scores as the FRESHEST signal).
# ---------------------------------------------------------------------------

def test_parse_date_rejects_future_dates():
    from prospector.signals import base
    assert base.parse_date("2099-06-01") is None
    assert base.parse_date("June 1, 2099") is None
    assert base.parse_date("2030-01-01") is None
    # A real past date still parses.
    assert base.parse_date("2026-01-15") == "2026-01-15"
    # Today is allowed (a signal detected today is valid).
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).date().isoformat()
    assert base.parse_date(today) == today


def test_detect_rejects_future_event_date(icp, monkeypatch):
    """A funding snippet carrying a far-future dateline must not surface as a
    fresh signal: its signal_date is dropped to None (parse_date guard)."""
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    search_fn = make_search_fn([
        {"url": "https://news.example.com/future",
         "title": "Acme Proptech raises Series B",
         "description": "Acme Proptech raised funds in Riyadh. June 1, 2099."},
    ])
    sigs = funding.detector.detect(icp, search_fn=search_fn, limit=20)
    assert len(sigs) == 1
    assert sigs[0].signal_date is None, "future dateline must not be stored"
