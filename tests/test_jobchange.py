"""Offline tests for the job-change / leadership-change detector.

No live network, no live LLM. We inject a fake ``search_fn`` returning canned
appointment headlines and assert extraction, classification, and skip behavior.
"""

from __future__ import annotations

import prospector.signals.jobchange as jc
from prospector.icp import default_icp
from prospector.signals.base import Signal, persist_signals
from prospector import db


def make_search(canned):
    """Return a fake search_fn matching search(query,*,limit,time_range,language).

    ``canned`` is the full list of result dicts; the first query gets them all,
    subsequent queries return nothing (so we test dedup + single-pass behavior).
    """
    calls = {"n": 0}

    def search_fn(query, *, limit=10, time_range=None, language=None):
        calls["n"] += 1
        # Contract sanity: the detector must ask for recent results.
        assert time_range == "month"
        if calls["n"] == 1:
            return list(canned)
        return []

    search_fn.calls = calls
    return search_fn


# --------------------------------------------------------------------------
# parse_appointment heuristics
# --------------------------------------------------------------------------
def test_parse_person_appointed_title_at_company():
    p = jc.parse_appointment(
        "Jane Smith appointed Chief Marketing Officer at Acme Robotics",
        "The proptech firm announced the move this week.",
    )
    assert p is not None
    assert p["person"] == "Jane Smith"
    assert "Chief Marketing Officer" in p["title"]
    assert p["company"] == "Acme Robotics"


def test_parse_company_names_person_as_title():
    p = jc.parse_appointment("Globex Properties names Omar Khan as Chief Financial Officer", "")
    assert p is not None
    assert p["person"] == "Omar Khan"
    assert "Chief Financial Officer" in p["title"]
    assert p["company"] == "Globex Properties"


def test_parse_person_joins_company_as_title():
    p = jc.parse_appointment("Sarah Lee joins Initech Realty as Head of Sales", "")
    assert p is not None
    assert p["person"] == "Sarah Lee"
    assert "Head of Sales" in p["title"]
    assert p["company"] == "Initech Realty"


def test_parse_skips_when_no_company():
    # Headline with a role but no recoverable company name -> None (no fabrication).
    assert jc.parse_appointment("Jane Smith promoted to Chief Executive Officer", "") is None
    assert jc.parse_appointment("New leadership announced for the new year", "") is None


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------
def test_classify_csuite_is_leadership_change():
    assert jc.classify_kind("Chief Executive Officer") == "leadership_change"
    assert jc.classify_kind("CFO") == "leadership_change"
    assert jc.classify_kind("Founder and President") == "leadership_change"


def test_classify_non_csuite_is_job_change():
    assert jc.classify_kind("Head of Sales") == "job_change"
    assert jc.classify_kind("Marketing Manager") == "job_change"
    assert jc.classify_kind(None) == "job_change"


# --------------------------------------------------------------------------
# query building
# --------------------------------------------------------------------------
def test_build_queries_bounded_and_linkedin_lane():
    icp = default_icp(titles=["CMO"], industries=["proptech"], geos=["Saudi Arabia"])
    qs = jc.build_queries(icp)
    assert len(qs) <= 8
    assert any("linkedin.com/in" in q for q in qs)
    assert any("appointed" in q.lower() for q in qs)
    # ICP focus is woven into the queries.
    assert any("CMO" in q for q in qs)


# --------------------------------------------------------------------------
# end-to-end detect (offline, injected search_fn)
# --------------------------------------------------------------------------
def test_detect_extracts_and_classifies(monkeypatch):
    # Force the offline heuristic path so the legacy regex assertions hold
    # deterministically (no network, no LLM).
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    icp = default_icp(titles=["CMO", "CFO"], industries=["real estate"], geos=["UAE"])
    canned = [
        {
            "url": "https://news.example.com/a",
            "title": "Acme Robotics names Jane Smith as Chief Marketing Officer",
            "description": "Announced on 2026-05-20 in Dubai.",
        },
        {
            "url": "https://news.example.com/b",
            "title": "Sarah Lee joins Initech Realty as Head of Sales",
            "description": "The appointment was confirmed on 2026-05-18.",
        },
        {
            # No company recoverable -> must be skipped.
            "url": "https://news.example.com/c",
            "title": "Industry leaders gather for the annual summit",
            "description": "A roundup of recent moves.",
        },
        {
            "url": "https://www.linkedin.com/in/omar-khan-123",
            "title": "Omar Khan appointed Chief Financial Officer at Globex Properties",
            "description": "Omar starts his new position this month.",
        },
    ]
    sf = make_search(canned)
    sigs = jc.detector.detect(icp, search_fn=sf, limit=20)

    # Three valid signals; the no-company headline was skipped.
    assert len(sigs) == 3
    by_company = {s.company_name: s for s in sigs}
    assert set(by_company) == {"Acme Robotics", "Initech Realty", "Globex Properties"}

    acme = by_company["Acme Robotics"]
    assert acme.kind == "leadership_change"
    assert acme.contact_name == "Jane Smith"
    assert "Chief Marketing Officer" in (acme.contact_title or "")
    assert acme.source == "searxng:jobchange"
    assert acme.signal_date == "2026-05-20"
    assert acme.contact_linkedin is None  # not a linkedin profile URL

    initech = by_company["Initech Realty"]
    assert initech.kind == "job_change"  # Head of Sales is not C-suite
    assert initech.contact_name == "Sarah Lee"

    globex = by_company["Globex Properties"]
    assert globex.kind == "leadership_change"
    assert globex.contact_name == "Omar Khan"
    # linkedin.com/in URL -> captured as the contact's linkedin.
    assert globex.contact_linkedin == "https://www.linkedin.com/in/omar-khan-123"


def test_detect_returns_only_signals(monkeypatch):
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    icp = default_icp(titles=["CMO"])
    sf = make_search([
        {"url": "https://x/1", "title": "Acme Corp names Jane Doe as Chief Executive Officer",
         "description": ""},
    ])
    sigs = jc.detector.detect(icp, search_fn=sf, limit=5)
    assert all(isinstance(s, Signal) for s in sigs)
    assert len(sigs) == 1


def test_detect_survives_search_exception():
    icp = default_icp(titles=["CMO"])

    def boom(query, *, limit=10, time_range=None, language=None):
        raise RuntimeError("searxng down")

    # A flaky backend must never crash the harvest run.
    assert jc.detector.detect(icp, search_fn=boom, limit=5) == []


def test_detect_signals_persist_cleanly(monkeypatch):
    monkeypatch.setattr("prospector.signals.extract.llm_extract", lambda *a, **k: None)
    icp = default_icp(titles=["CFO"])
    sf = make_search([
        {"url": "https://news/x", "title": "Globex Properties names Omar Khan as Chief Financial Officer",
         "description": "Confirmed 2026-05-19."},
    ])
    sigs = jc.detector.detect(icp, search_fn=sf, limit=5)
    conn = db.init_db(":memory:")
    out = persist_signals(conn, sigs)
    assert out["signals_persisted"] == 1
    assert out["companies_touched"] == 1
    row = conn.execute("SELECT kind, company_id, contact_id FROM signals").fetchone()
    assert row["kind"] == "leadership_change"
    assert row["company_id"] is not None
    assert row["contact_id"] is not None


def test_module_level_detector_contract():
    assert jc.detector.name == "jobchange"
    assert jc.detector.kind == "job_change"
    assert isinstance(jc.detector, jc.JobChangeDetector)


# --------------------------------------------------------------------------
# LLM path (smart_extract returns clean entities, no regex involved)
# --------------------------------------------------------------------------
def test_detect_llm_path_builds_signals(monkeypatch):
    # When the shared extractor returns clean entities, the detector must build
    # Signals straight from them (right kind, company, contact fields, dates,
    # linkedin capture) without depending on the noisy regex at all.
    icp = default_icp(titles=["CEO"], industries=["real estate"], geos=["Saudi Arabia"])

    clean = [
        {
            "url": "https://www.linkedin.com/in/sami-al-faisal",
            "title": "Sami Al Faisal joins Dar Al Arkan",
            "company": "Dar Al Arkan",
            "person": "Sami Al Faisal",
            "person_title": "Chief Executive Officer",
            "summary": "Dar Al Arkan named Sami Al Faisal as its new CEO.",
            "date": "2026-05-30",
        },
        {
            "url": "https://news.example.com/retal",
            "title": "Retal Urban Development strengthens its sales team",
            "company": "Retal Urban Development",
            "person": "Lina Hadid",
            "person_title": "Head of Sales",
            "summary": "Retal appointed Lina Hadid to lead its sales organization.",
            "date": "2026-05-28",
        },
    ]
    monkeypatch.setattr("prospector.signals.extract.smart_extract", lambda *a, **k: clean)

    # search_fn just needs to return *something* so raw is non-empty; its
    # content is irrelevant because smart_extract is stubbed.
    sf = make_search([{"url": "https://seed/1", "title": "seed", "description": ""}])
    sigs = jc.detector.detect(icp, search_fn=sf, limit=20)

    assert len(sigs) == 2
    by_company = {s.company_name: s for s in sigs}
    assert set(by_company) == {"Dar Al Arkan", "Retal Urban Development"}

    dar = by_company["Dar Al Arkan"]
    assert dar.kind == "leadership_change"  # Chief Executive Officer -> C-suite
    assert dar.contact_name == "Sami Al Faisal"
    assert dar.contact_title == "Chief Executive Officer"
    assert dar.summary == "Dar Al Arkan named Sami Al Faisal as its new CEO."
    assert dar.source == "searxng:jobchange"
    assert dar.signal_date == "2026-05-30"
    # linkedin.com/in URL is captured as the contact's linkedin profile.
    assert dar.contact_linkedin == "https://www.linkedin.com/in/sami-al-faisal"

    retal = by_company["Retal Urban Development"]
    assert retal.kind == "job_change"  # Head of Sales is not C-suite
    assert retal.contact_name == "Lina Hadid"
    assert retal.contact_linkedin is None  # not a linkedin profile URL


def test_detect_llm_path_empty_yields_no_signals(monkeypatch):
    # An irrelevant/empty entity list (everything filtered out by the ICP-aware
    # LLM stage) must yield zero signals, never a fabricated one.
    icp = default_icp(titles=["CMO"], industries=["proptech"])
    monkeypatch.setattr("prospector.signals.extract.smart_extract", lambda *a, **k: [])

    sf = make_search([
        {"url": "https://seed/1",
         "title": "Arkan is a funded company having a great year",
         "description": "Generic listicle noise that is not an appointment."},
    ])
    sigs = jc.detector.detect(icp, search_fn=sf, limit=20)
    assert sigs == []


def test_detect_llm_path_skips_entity_without_company(monkeypatch):
    # smart_extract should already drop company-less entities, but the detector
    # must defend against a stray one rather than fabricate a Signal.
    icp = default_icp(titles=["CEO"])
    clean = [
        {"url": "https://news/x", "title": "Mystery appointment", "company": "",
         "person": "Jane Doe", "person_title": "CEO", "summary": "no company",
         "date": "2026-05-30"},
        {"url": "https://news/y", "title": "ROSHN names a new CFO",
         "company": "ROSHN", "person": "Omar Khan", "person_title": "CFO",
         "summary": "ROSHN appointed Omar Khan as CFO.", "date": "2026-05-29"},
    ]
    monkeypatch.setattr("prospector.signals.extract.smart_extract", lambda *a, **k: clean)
    sf = make_search([{"url": "https://seed/1", "title": "seed", "description": ""}])
    sigs = jc.detector.detect(icp, search_fn=sf, limit=20)

    assert len(sigs) == 1
    assert sigs[0].company_name == "ROSHN"
    assert sigs[0].kind == "leadership_change"
    assert sigs[0].contact_name == "Omar Khan"


def test_heuristic_adapter_shape():
    # The offline fallback adapter returns the shared entity shape, or None when
    # no company is recoverable (never fabricate).
    h = jc._heuristic({
        "url": "https://news/z",
        "title": "Globex Properties names Omar Khan as Chief Financial Officer",
        "description": "Confirmed 2026-05-19.",
    })
    assert h is not None
    assert h["company"] == "Globex Properties"
    assert h["person"] == "Omar Khan"
    assert "Chief Financial Officer" in h["person_title"]
    assert h["date"] == "2026-05-19"

    # No recoverable company -> None.
    assert jc._heuristic({
        "url": "https://news/none",
        "title": "Industry leaders gather for the annual summit",
        "description": "A roundup of recent moves.",
    }) is None
