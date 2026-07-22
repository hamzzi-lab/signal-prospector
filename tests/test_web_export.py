"""Browser export + Push-to-CRM (P0.5).

export.py is fully built (CSV/XLSX + HubSpot/Pipedrive push) but unreachable from
the UI, so leads can only leave the tool via SSH+SCP. These tests pin the routes
that complete the prospecting-to-sales handoff in the browser:

  * GET /export.csv streams a CSV download honoring the status/min_score filter;
  * GET /export.xlsx streams an XLSX (zip) download;
  * POST /export/crm/<target> pushes when configured, and flashes a clear error
    (never silently no-ops) when the CRM token is missing.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod
from prospector.web.app import create_app


@pytest.fixture
def seeded(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", industries=["real estate"])
    icp_id = db.upsert_icp(conn, "KSA RE", cfg)
    for name, score, status in [("AcmeHigh", 90, "qualified"), ("LowCo", 40, "new")]:
        cid = db.upsert_company(conn, {"name": name, "source": "t"})
        sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                      "title": f"{name} raises", "strength": 0.9})
        db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": score,
                              "top_signal_id": sid, "status": status})
    return conn, icp_id


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_export_csv_downloads_all(seeded):
    r = _client().get("/export.csv")
    assert r.status_code == 200
    assert "text/csv" in r.content_type
    assert "attachment" in r.headers.get("Content-Disposition", "")
    body = r.data.decode()
    assert "company" in body                 # header row
    assert "AcmeHigh" in body and "LowCo" in body


def test_export_csv_honors_min_score(seeded):
    body = _client().get("/export.csv?min_score=80").data.decode()
    assert "AcmeHigh" in body
    assert "LowCo" not in body


def test_export_csv_honors_status(seeded):
    body = _client().get("/export.csv?status=qualified").data.decode()
    assert "AcmeHigh" in body
    assert "LowCo" not in body


def test_export_csv_honors_search_query(seeded):
    """The exported file must match the on-screen filtered view: a ?q= search
    that shows one lead must export only that lead, not the full list (F9)."""
    body = _client().get("/export.csv?q=acmehigh").data.decode()
    assert "AcmeHigh" in body
    assert "LowCo" not in body


def test_export_xlsx_honors_search_query(seeded):
    import io, openpyxl
    data = _client().get("/export.xlsx?q=acmehigh").data
    ws = openpyxl.load_workbook(io.BytesIO(data))["Leads"]
    names = [row[0] for row in ws.iter_rows(min_row=2, values_only=True)]
    assert "AcmeHigh" in names
    assert "LowCo" not in names


def test_export_xlsx_downloads(seeded):
    r = _client().get("/export.xlsx")
    assert r.status_code == 200
    assert "spreadsheet" in r.content_type
    assert r.data[:2] == b"PK"               # xlsx is a zip container


def test_crm_push_unconfigured_flashes_error(seeded):
    body = _client().post("/export/crm/hubspot",
                          follow_redirects=True).data.decode().lower()
    assert "flash-error" in body or "not configured" in body


def test_crm_push_configured_reports_count(seeded, monkeypatch):
    monkeypatch.setattr("prospector.export._crm_configured", lambda target: True)
    monkeypatch.setattr("prospector.export.sync_leads",
                        lambda conn, **k: {"target": "hubspot", "pushed": 1, "total": 1})
    body = _client().post("/export/crm/hubspot",
                          follow_redirects=True).data.decode().lower()
    assert "pushed 1" in body and "flash-success" in body


def test_crm_push_unknown_target(seeded):
    r = _client().post("/export/crm/salesforce", follow_redirects=True)
    assert r.status_code == 200
    assert "unknown" in r.data.decode().lower() or "flash-error" in r.data.decode().lower()


def test_leads_page_has_export_links(seeded):
    body = _client().get("/leads").data.decode()
    assert "/export.csv" in body
    assert "/export.xlsx" in body
