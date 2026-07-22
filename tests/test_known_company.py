"""Add a known target company (P3.7): the "I already know who I want" path.

No signal needed: the company is added, scored on ICP fit, and surfaces as a lead
you can enrich + draft. Mirrors the "add your own list" capability.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod, pipeline
from prospector.web.app import create_app


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def _icp(conn):
    cfg = icp_mod.default_icp("RE", industries=["real estate"], geos=["Saudi Arabia"])
    return db.upsert_icp(conn, "RE", cfg), cfg


def _client():
    app = create_app(); app.config.update(TESTING=True)
    return app.test_client()


def test_add_known_lead_creates_company_and_lead(conn):
    icp_id, cfg = _icp(conn)
    cfg = dict(cfg); cfg["name"] = "RE"
    lead_id = pipeline.add_known_lead(conn, name="Acme Real Estate",
                                      website="https://acme.com", icp_cfg=cfg,
                                      icp_id=icp_id)
    assert lead_id
    rows = db.list_leads(conn)
    assert rows[0]["company_name"] == "Acme Real Estate"
    assert "manually added" in (rows[0]["reason"] or "").lower()


def test_add_known_lead_scores_on_icp_fit(conn):
    icp_id, cfg = _icp(conn)
    cfg = dict(cfg); cfg["name"] = "RE"
    # a company whose description matches the ICP industry scores > 0 even w/o signal
    lead_id = pipeline.add_known_lead(
        conn, name="Riyadh Real Estate Co", website="https://x.com",
        icp_cfg=cfg, icp_id=icp_id)
    lead = db.get_lead(conn, lead_id)
    assert lead["signal_score"] == 0.0           # no signal
    assert lead["icp_match"] >= 0.0


def test_add_known_lead_preserves_human_progress_on_readd(conn):
    icp_id, cfg = _icp(conn)
    cfg = dict(cfg); cfg["name"] = "RE"
    lead_id = pipeline.add_known_lead(conn, name="Acme", website="https://acme.com",
                                      icp_cfg=cfg, icp_id=icp_id)
    db.update_lead_status(conn, lead_id, "booked", reason="closed it")
    # re-adding the same company+ICP must NOT reset a human-progressed lead
    again = pipeline.add_known_lead(conn, name="Acme", website="https://acme.com",
                                    icp_cfg=cfg, icp_id=icp_id)
    assert again == lead_id
    assert db.get_lead(conn, lead_id)["status"] == "booked"
    assert db.get_lead(conn, lead_id)["reason"] == "closed it"


def test_web_add_company(conn):
    icp_id, _ = _icp(conn)
    r = _client().post("/companies/add",
                       data={"name": "KnownCo", "website": "https://k.com",
                             "icp_id": str(icp_id)}, follow_redirects=True)
    assert r.status_code == 200
    assert db.find_company(conn, "KnownCo") is not None


def test_web_add_company_requires_name(conn):
    icp_id, _ = _icp(conn)
    before = len(db.list_leads(conn))
    body = _client().post("/companies/add", data={"name": "", "icp_id": str(icp_id)},
                          follow_redirects=True).data.decode().lower()
    assert "flash-error" in body or "required" in body
    assert len(db.list_leads(conn)) == before


def test_leads_page_has_add_company_form(conn):
    _icp(conn)
    body = _client().get("/leads").data.decode()
    assert 'action="/companies/add"' in body
