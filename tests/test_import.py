"""CSV/XLSX bulk import (P5.2).

Clay let a user bring their OWN list and run the waterfall over it.
Prospector had export but NO import path, so a known target list could not enter the
free enrichment pipeline. These tests pin:

  * a TOLERANT column parser (header aliases, CSV + XLSX, BOM/delimiter, a bare
    company list with no recognizable header) that never fabricates;
  * import_rows that reuses the merge-safe upsert + add_known_lead path (so a
    re-import does not duplicate) and attaches a provided contact;
  * POST /import that creates leads and QUEUES the existing enrich job over the
    imported rows, and fails soft on a bad file / missing ICP.
"""

from __future__ import annotations

import io

import pytest

from prospector import db, icp as icp_mod, import_leads
from prospector.web.app import create_app


# --------------------------------------------------------------------------
# parser
# --------------------------------------------------------------------------
def test_parse_csv_standard_headers():
    data = b"company,website,contact,title,email\n" \
           b"Acme Corp,https://acme.com,Jane Doe,CEO,jane@acme.com\n"
    rows = import_leads.parse_rows(data, "list.csv")
    assert len(rows) == 1
    r = rows[0]
    assert r["company"] == "Acme Corp"
    assert r["website"] == "https://acme.com"
    assert r["contact_name"] == "Jane Doe"
    assert r["contact_title"] == "CEO"
    assert r["contact_email"] == "jane@acme.com"


def test_parse_csv_tolerant_aliases():
    # "Company Name" / "Web Site" / "Email Address" / "Job Title" must all map.
    data = b"Company Name,Web Site,Full Name,Job Title,Email Address\n" \
           b"Beta LLC,beta.io,John Roe,Head of Growth,john@beta.io\n"
    rows = import_leads.parse_rows(data, "list.csv")
    assert rows[0]["company"] == "Beta LLC"
    assert rows[0]["website"] == "beta.io"
    assert rows[0]["contact_name"] == "John Roe"
    assert rows[0]["contact_title"] == "Head of Growth"
    assert rows[0]["contact_email"] == "john@beta.io"


def test_parse_bare_company_list_keeps_all_rows():
    # A bare one-company-per-line list (no recognizable header) must keep EVERY
    # company. The old behavior dropped row 0 as a 'header', silently losing the
    # first target. With no alias match, all rows are treated as data.
    data = b"Acme Corp\nBeta LLC\nGamma Inc\n"
    rows = import_leads.parse_rows(data, "list.csv")
    assert [r["company"] for r in rows] == ["Acme Corp", "Beta LLC", "Gamma Inc"]


def test_parse_no_alias_header_is_treated_as_data():
    # When row 0 matches no alias there is no reliable way to tell a label header
    # from a real company, so we keep it (the safe choice for a headerless list).
    data = b"my targets\nGamma Holdings\nDelta Ventures\n"
    rows = import_leads.parse_rows(data, "list.csv")
    assert [r["company"] for r in rows] == ["my targets", "Gamma Holdings", "Delta Ventures"]


def test_parse_recognized_header_is_consumed():
    # A real alias header IS consumed (not imported as a company).
    data = b"company\nGamma Holdings\nDelta Ventures\n"
    rows = import_leads.parse_rows(data, "list.csv")
    assert [r["company"] for r in rows] == ["Gamma Holdings", "Delta Ventures"]


def test_parse_skips_blank_company_rows():
    data = b"company,email\nReal Co,a@x.com\n, orphan@x.com\n,\n"
    rows = import_leads.parse_rows(data, "list.csv")
    assert [r["company"] for r in rows] == ["Real Co"]


def test_parse_handles_bom_and_semicolon_delimiter():
    data = "﻿company;website\nÉpsilon SA;eps.fr\n".encode("utf-8")
    rows = import_leads.parse_rows(data, "list.csv")
    assert rows[0]["company"] == "Épsilon SA"
    assert rows[0]["website"] == "eps.fr"


def test_parse_xlsx():
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Company", "Website", "Email"])
    ws.append(["Zeta Inc", "zeta.com", "z@zeta.com"])
    buf = io.BytesIO()
    wb.save(buf)
    rows = import_leads.parse_rows(buf.getvalue(), "list.xlsx")
    assert rows[0]["company"] == "Zeta Inc"
    assert rows[0]["website"] == "zeta.com"
    assert rows[0]["contact_email"] == "z@zeta.com"


def test_parse_garbage_returns_empty_not_crash():
    rows = import_leads.parse_rows(b"\x00\x01\x02 not a spreadsheet", "junk.xlsx")
    assert rows == []


# --------------------------------------------------------------------------
# import_rows (merge-safe, reuses add_known_lead)
# --------------------------------------------------------------------------
@pytest.fixture
def seeded(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", industries=["real estate"])
    icp_id = db.upsert_icp(conn, cfg["name"], cfg)
    return conn, icp_id, cfg


def test_import_rows_creates_companies_and_leads(seeded):
    conn, icp_id, cfg = seeded
    rows = [{"company": "Acme Corp", "website": "https://acme.com"},
            {"company": "Beta LLC", "website": None}]
    stats = import_leads.import_rows(conn, rows, icp_cfg=cfg, icp_id=icp_id)
    assert stats["leads"] == 2
    assert db.stats(conn)["companies"] == 2
    leads = db.list_leads(conn, limit=10)
    assert {l["company_name"] for l in leads} == {"Acme Corp", "Beta LLC"}


def test_import_rows_attaches_provided_contact_unverified(seeded):
    conn, icp_id, cfg = seeded
    rows = [{"company": "Acme Corp", "website": "https://acme.com",
             "contact_name": "Jane Doe", "contact_title": "CEO",
             "contact_email": "jane@acme.com"}]
    import_leads.import_rows(conn, rows, icp_cfg=cfg, icp_id=icp_id)
    cid = db.list_leads(conn, limit=1)[0]["company_id"]
    contacts = db.get_contacts(conn, cid)
    assert len(contacts) == 1
    assert contacts[0]["name"] == "Jane Doe"
    assert contacts[0]["email"] == "jane@acme.com"
    # imported emails are NOT verified at import time (P5.9 re-enrich verifies)
    assert contacts[0]["email_status"] == "unknown"


def test_import_rows_is_merge_safe_on_reimport(seeded):
    conn, icp_id, cfg = seeded
    rows = [{"company": "Acme Corp", "website": "https://acme.com"}]
    import_leads.import_rows(conn, rows, icp_cfg=cfg, icp_id=icp_id)
    import_leads.import_rows(conn, rows, icp_cfg=cfg, icp_id=icp_id)
    assert db.stats(conn)["companies"] == 1
    assert len(db.list_leads(conn, limit=10)) == 1


# --------------------------------------------------------------------------
# web route
# --------------------------------------------------------------------------
def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_import_route_creates_leads_and_queues_enrichment(seeded, monkeypatch):
    conn, icp_id, cfg = seeded
    calls = {}
    monkeypatch.setattr("prospector.jobs.start_job",
                        lambda kind, **kw: calls.update(kind=kind, **kw) or 7)
    csv = b"company,website\nAcme Corp,acme.com\nBeta LLC,beta.io\n"
    r = _client().post("/import", data={
        "icp_id": str(icp_id),
        "file": (io.BytesIO(csv), "list.csv"),
    }, content_type="multipart/form-data")
    assert r.status_code in (301, 302)
    assert len(db.list_leads(conn, limit=10)) == 2
    assert calls["kind"] == "enrich"
    assert calls["icp_id"] == icp_id


def test_import_route_requires_icp(seeded, monkeypatch):
    conn, icp_id, cfg = seeded
    monkeypatch.setattr("prospector.jobs.start_job", lambda kind, **kw: 1)
    csv = b"company\nAcme Corp\n"
    r = _client().post("/import", data={"file": (io.BytesIO(csv), "list.csv")},
                       content_type="multipart/form-data", follow_redirects=True)
    assert b"flash-error" in r.data
    assert db.stats(conn)["companies"] == 0


def test_import_route_handles_garbage_file(seeded, monkeypatch):
    conn, icp_id, cfg = seeded
    monkeypatch.setattr("prospector.jobs.start_job", lambda kind, **kw: 1)
    r = _client().post("/import", data={
        "icp_id": str(icp_id),
        "file": (io.BytesIO(b"\x00\x01\x02"), "junk.xlsx"),
    }, content_type="multipart/form-data", follow_redirects=True)
    assert r.status_code == 200          # no 500
    assert db.stats(conn)["companies"] == 0
