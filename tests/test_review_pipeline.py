"""Regression tests for the two confirmed pipeline review findings.

FIX 1: rescore must not clobber a human-set status OR its reason.
FIX 2: the contact-less placeholder lead must be removed once a real
       contact-level lead exists (but kept if it already carries a message).

All offline: no network, no LLM. We drive ``pipeline.score_company`` /
``pipeline.rescore`` directly against an in-tmp SQLite db.
"""

import pytest

from prospector import db, icp as icp_mod, pipeline


def _today_iso():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).date().isoformat()


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    c = db.init_db(dbpath)
    yield c
    c.close()


@pytest.fixture
def icp_cfg():
    return icp_mod.default_icp(
        "KSA RE",
        titles=["CEO", "Managing Director"],
        industries=["real estate"],
        geos=["Saudi Arabia", "Riyadh"],
        keywords=["off-plan", "residential"],
        competitors=["ROSHN"],
    )


def _seed_company_with_signal(conn):
    cid = db.upsert_company(conn, {
        "name": "Acme Real Estate",
        "industry": "real estate",
        "hq_geo": "Riyadh, Saudi Arabia",
        "description": "Riyadh off-plan residential developer",
    })
    db.insert_signal(conn, {
        "company_id": cid,
        "kind": "funding",
        "title": "Acme raises $25M Series A",
        "summary": "Acme Real Estate raised $25M to expand in Riyadh.",
        "url": "https://news.x/acme-25m",
        "source": "funding",
        "signal_date": _today_iso(),
        "strength": 0.9,
    })
    return cid


def _add_ceo_contact(conn, company_id):
    return db.upsert_contact(conn, {
        "company_id": company_id,
        "name": "Khalid Al-Otaibi",
        "title": "CEO",
        "language": "en",
    })


# --------------------------------------------------------------------------
# FIX 1
# --------------------------------------------------------------------------
def test_fresh_lead_reaches_qualified_on_first_scoring(conn, icp_cfg):
    """A brand-new strong lead must still auto-advance to 'qualified'."""
    cid = _seed_company_with_signal(conn)
    icp_id = db.upsert_icp(conn, icp_cfg["name"], icp_cfg)
    _add_ceo_contact(conn, cid)

    company = db.get_company(conn, cid)
    lead_ids = pipeline.score_company(conn, company, icp_cfg, icp_id)
    assert lead_ids, "scoring must materialize a lead"

    lead = db.get_lead(conn, lead_ids[0])
    assert lead["score"] >= pipeline.QUALIFY_THRESHOLD
    assert lead["status"] == "qualified"
    assert lead["reason"], "fresh lead must carry the computed reason"


def test_human_disqualified_status_and_reason_survive_rescore(conn, icp_cfg):
    """A human-set 'disqualified' status AND its custom reason persist a rescore."""
    cid = _seed_company_with_signal(conn)
    icp_id = db.upsert_icp(conn, icp_cfg["name"], icp_cfg)
    _add_ceo_contact(conn, cid)

    company = db.get_company(conn, cid)
    lead_ids = pipeline.score_company(conn, company, icp_cfg, icp_id)
    lead_id = lead_ids[0]
    # baseline: auto-advanced to qualified with a computed reason
    assert db.get_lead(conn, lead_id)["status"] == "qualified"

    # a human overrides: disqualify with their own rationale
    human_reason = "Not a fit, already a customer of a competitor."
    db.update_lead_status(conn, lead_id, "disqualified", reason=human_reason)

    # rescore must NOT clobber either field
    pipeline.rescore(conn, icp_cfg, icp_id)

    after = db.get_lead(conn, lead_id)
    assert after["status"] == "disqualified", "human status must survive"
    assert after["reason"] == human_reason, "human reason must survive"


def test_human_qualified_status_survives_rescore(conn, icp_cfg):
    """A human-set 'qualified' (status != 'new') is also frozen against auto-advance."""
    cid = _seed_company_with_signal(conn)
    icp_id = db.upsert_icp(conn, icp_cfg["name"], icp_cfg)
    _add_ceo_contact(conn, cid)

    company = db.get_company(conn, cid)
    lead_id = pipeline.score_company(conn, company, icp_cfg, icp_id)[0]

    human_reason = "Manually vetted, hot prospect."
    db.update_lead_status(conn, lead_id, "qualified", reason=human_reason)
    pipeline.rescore(conn, icp_cfg, icp_id)

    after = db.get_lead(conn, lead_id)
    assert after["status"] == "qualified"
    assert after["reason"] == human_reason


# --------------------------------------------------------------------------
# FIX 2
# --------------------------------------------------------------------------
def test_placeholder_removed_once_contact_lead_exists(conn, icp_cfg):
    """Contact-less placeholder is dropped after a contact-level lead appears."""
    cid = _seed_company_with_signal(conn)
    icp_id = db.upsert_icp(conn, icp_cfg["name"], icp_cfg)

    # first pass: no contacts -> company-level (NULL-contact) placeholder
    company = db.get_company(conn, cid)
    pipeline.score_company(conn, company, icp_cfg, icp_id)
    placeholder = conn.execute(
        "SELECT id FROM leads WHERE company_id=? AND contact_id IS NULL AND icp_id IS ?",
        (cid, icp_id),
    ).fetchone()
    assert placeholder is not None, "contact-less company gets a placeholder lead"

    # enrichment adds a contact -> re-score creates a contact-level lead
    _add_ceo_contact(conn, cid)
    pipeline.score_company(conn, company, icp_cfg, icp_id)

    placeholder_after = conn.execute(
        "SELECT id FROM leads WHERE company_id=? AND contact_id IS NULL AND icp_id IS ?",
        (cid, icp_id),
    ).fetchone()
    assert placeholder_after is None, "stale placeholder must be removed"

    contact_lead = conn.execute(
        "SELECT id FROM leads WHERE company_id=? AND contact_id IS NOT NULL AND icp_id IS ?",
        (cid, icp_id),
    ).fetchone()
    assert contact_lead is not None, "the contact-level lead replaces it"


def test_placeholder_kept_if_it_has_a_message(conn, icp_cfg):
    """A placeholder that already carries a drafted message is NOT deleted."""
    cid = _seed_company_with_signal(conn)
    icp_id = db.upsert_icp(conn, icp_cfg["name"], icp_cfg)

    company = db.get_company(conn, cid)
    pipeline.score_company(conn, company, icp_cfg, icp_id)
    placeholder_id = conn.execute(
        "SELECT id FROM leads WHERE company_id=? AND contact_id IS NULL AND icp_id IS ?",
        (cid, icp_id),
    ).fetchone()["id"]

    # a draft was already produced against the placeholder
    db.insert_message(conn, {"lead_id": placeholder_id, "subject": "Hi", "body": "Hello"})

    # now a contact appears and we re-score
    _add_ceo_contact(conn, cid)
    pipeline.score_company(conn, company, icp_cfg, icp_id)

    still = db.get_lead(conn, placeholder_id)
    assert still is not None, "placeholder with message history must be preserved"
    assert still["contact_id"] is None
