"""Offline tests for prospector.export.

No live network, no live LLM. The DB is an in-memory sqlite via
prospector.db.init_db(":memory:"). CRM tokens are forced empty so hubspot/pipedrive
pushes stay no-op (never touch the network).
"""

from __future__ import annotations

import csv

import pytest

from prospector import config, db, export


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def conn():
    c = db.init_db(":memory:")
    yield c
    c.close()


@pytest.fixture(autouse=True)
def no_crm_tokens(monkeypatch):
    """Guarantee CRM pushes are no-ops regardless of the box's real env."""
    monkeypatch.setattr(config, "HUBSPOT_TOKEN", "", raising=False)
    monkeypatch.setattr(config, "PIPEDRIVE_TOKEN", "", raising=False)
    monkeypatch.setattr(config, "PIPEDRIVE_DOMAIN", "", raising=False)


def _seed(conn, *, with_email=True, em_dash_in_reason=False):
    """Seed one fully populated lead and one lead with a missing email."""
    icp_id = db.upsert_icp(conn, "Test ICP", {"titles": ["CTO"]})

    # Lead 1: complete, optionally with an em-dash in its reason to prove the
    # exporter strips it.
    c1 = db.upsert_company(conn, {
        "name": "Acme Robotics", "domain": "acme.example",
        "industry": "Manufacturing", "source": "test",
    })
    ct1 = db.upsert_contact(conn, {
        "company_id": c1, "name": "Dana Lee", "title": "CTO",
        "email": "dana@acme.example", "source": "test",
    })
    sig1 = db.insert_signal(conn, {
        "company_id": c1, "kind": "funding",
        "title": "Acme raises Series B",
        "url": "https://news.example/acme-series-b", "source": "test",
        "strength": 0.9,
    })
    reason1 = "Strong ICP fit"
    if em_dash_in_reason:
        # Intentionally inject banned dashes to verify they are stripped.
        reason1 = "Strong ICP fit — recent funding – act now"
    db.upsert_lead(conn, {
        "company_id": c1, "contact_id": ct1, "icp_id": icp_id,
        "score": 87.5, "top_signal_id": sig1, "reason": reason1,
    })
    db.update_lead_status(conn, 1, "qualified")

    # Lead 2: no contact email (missing -> should render "n/a").
    c2 = db.upsert_company(conn, {
        "name": "Globex", "domain": "globex.example",
        "industry": "SaaS", "source": "test",
    })
    ct2 = db.upsert_contact(conn, {
        "company_id": c2, "name": "Sam Park", "title": "VP Eng",
        "source": "test",  # no email on purpose
    })
    sig2 = db.insert_signal(conn, {
        "company_id": c2, "kind": "hiring",
        "title": "Globex hiring 5 engineers",
        "url": "https://jobs.example/globex", "source": "test",
        "strength": 0.6,
    })
    db.upsert_lead(conn, {
        "company_id": c2, "contact_id": ct2, "icp_id": icp_id,
        "score": 60.0, "top_signal_id": sig2, "reason": "Hiring surge",
    })
    return icp_id


def _assert_no_dashes(text: str):
    assert "—" not in text, "em-dash leaked into export"
    assert "–" not in text, "en-dash leaked into export"


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def test_export_includes_honest_email_confidence(conn, tmp_path):
    from prospector import enrich
    icp_id = db.upsert_icp(conn, "I", {"titles": ["CTO"]})
    cid = db.upsert_company(conn, {"name": "Acme", "domain": "acme.com", "source": "t"})
    ct = db.upsert_contact(conn, {"company_id": cid, "name": "Dana Lee", "title": "CTO",
                                  "email": "dana@acme.com", "email_status": "verified",
                                  "source": "t"})
    db.upsert_lead(conn, {"company_id": cid, "contact_id": ct, "icp_id": icp_id,
                          "score": 90, "status": "qualified"})
    out = tmp_path / "leads.csv"
    export.export_csv(conn, str(out))
    with open(out, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert "email_confidence" in export.COLUMNS
    # the buyer sees an honest confidence, never a bare "verified"
    assert rows[0]["email_confidence"] == enrich.email_status_label("verified")
    assert "verified" not in rows[0]["email_confidence"].lower()


def test_export_csv_basic(conn, tmp_path):
    _seed(conn, em_dash_in_reason=True)
    out = tmp_path / "leads.csv"
    n = export.export_csv(conn, str(out))

    assert out.exists()
    assert n == 2

    raw = out.read_text(encoding="utf-8")
    _assert_no_dashes(raw)
    # The injected em/en-dash in lead 1's reason must be gone, replaced by "-".
    assert "Strong ICP fit - recent funding - act now" in raw

    with open(out, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 2
    assert rows[0]["company"] == "Acme Robotics"
    assert rows[0]["email"] == "dana@acme.example"

    # Globex has no email -> "n/a".
    globex = next(r for r in rows if r["company"] == "Globex")
    assert globex["email"] == "n/a"

    # Header has exactly the contracted columns in order.
    assert list(rows[0].keys()) == export.COLUMNS


def test_export_csv_min_score_and_status(conn, tmp_path):
    _seed(conn)
    # min_score filters out the 60.0 Globex lead.
    out = tmp_path / "high.csv"
    n = export.export_csv(conn, str(out), min_score=80)
    assert n == 1

    # status filter: only the qualified Acme lead.
    out2 = tmp_path / "qual.csv"
    n2 = export.export_csv(conn, str(out2), status="qualified")
    assert n2 == 1


def test_export_csv_empty(conn, tmp_path):
    out = tmp_path / "empty.csv"
    n = export.export_csv(conn, str(out))
    assert n == 0
    assert out.exists()
    # Header still present.
    assert out.read_text(encoding="utf-8").startswith("company,")


# ---------------------------------------------------------------------------
# XLSX
# ---------------------------------------------------------------------------
def test_export_xlsx(conn, tmp_path):
    _seed(conn, em_dash_in_reason=True)
    out = tmp_path / "leads.xlsx"
    path = export.export_xlsx(conn, str(out))
    assert path == str(out)
    assert out.exists()

    import openpyxl

    wb = openpyxl.load_workbook(out)
    assert "Leads" in wb.sheetnames
    # Sheet name itself must be dash-free.
    for name in wb.sheetnames:
        _assert_no_dashes(name)

    ws = wb["Leads"]
    header = [c.value for c in ws[1]]
    assert header == export.COLUMNS
    # Header is bold.
    assert ws["A1"].font.bold is True
    # Header is frozen.
    assert ws.freeze_panes == "A2"

    # Two data rows.
    data_rows = list(ws.iter_rows(min_row=2, values_only=True))
    assert len(data_rows) == 2

    # No dashes anywhere in cell values; missing email rendered "n/a".
    flat = []
    for row in data_rows:
        for v in row:
            flat.append(str(v))
            _assert_no_dashes(str(v))
    assert "n/a" in flat  # Globex email


# ---------------------------------------------------------------------------
# Spreadsheet formula injection (CWE-1236)
#
# Company/contact/signal values come from untrusted scraped headlines + search
# results. A value beginning with = + - @ becomes a LIVE formula when the buyer
# opens the exported file. The exporter must neutralize it.
# ---------------------------------------------------------------------------

def _seed_formula_injection(conn):
    icp_id = db.upsert_icp(conn, "Inj ICP", {"titles": ["CEO"]})
    cid = db.upsert_company(conn, {"name": '=HYPERLINK("http://evil","x")',
                                   "domain": "evil.example", "source": "test"})
    ctid = db.upsert_contact(conn, {"company_id": cid, "name": "@SUM(A1)",
                                    "title": "CEO", "source": "test"})
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "news",
                                  "title": "=cmd|'/C calc'!A1",
                                  "url": "https://x.example/a", "source": "test",
                                  "strength": 0.9})
    db.upsert_lead(conn, {"company_id": cid, "contact_id": ctid, "icp_id": icp_id,
                          "score": 50.0, "top_signal_id": sid, "reason": "+1+1"})
    return icp_id


def test_export_csv_neutralizes_formula_injection(conn, tmp_path):
    _seed_formula_injection(conn)
    out = tmp_path / "inj.csv"
    export.export_csv(conn, str(out))
    with open(out, newline="") as fh:
        rows = list(csv.DictReader(fh))
    row = rows[0]
    # Every formula-leading cell is prefixed so a spreadsheet treats it as text.
    for col in ("company", "contact", "signal_title", "reason"):
        assert row[col].startswith("'"), f"{col}={row[col]!r} not neutralized"


def test_export_xlsx_stores_injection_as_text_not_formula(conn, tmp_path):
    _seed_formula_injection(conn)
    out = tmp_path / "inj.xlsx"
    export.export_xlsx(conn, str(out))
    import openpyxl
    ws = openpyxl.load_workbook(out)["Leads"]
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            # No cell may be a live formula.
            assert cell.data_type != "f", f"live formula in cell {cell.coordinate}: {cell.value!r}"
def test_push_hubspot_no_token():
    assert export.push_lead_to_hubspot({"company_name": "Acme"}) is False


def test_push_pipedrive_no_token():
    assert export.push_lead_to_pipedrive({"company_name": "Acme"}) is False


def test_push_pipedrive_needs_both_token_and_domain(monkeypatch):
    # Token without domain still no-ops.
    monkeypatch.setattr(config, "PIPEDRIVE_TOKEN", "tok", raising=False)
    monkeypatch.setattr(config, "PIPEDRIVE_DOMAIN", "", raising=False)
    assert export.push_lead_to_pipedrive({"company_name": "Acme"}) is False


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def test_sync_leads_csv(conn, tmp_path):
    _seed(conn)
    out = tmp_path / "sync.csv"
    stats = export.sync_leads(conn, target="csv", path=str(out))
    assert stats["target"] == "csv"
    assert stats["rows"] == 2
    assert out.exists()


def test_sync_leads_xlsx(conn, tmp_path):
    _seed(conn)
    out = tmp_path / "sync.xlsx"
    stats = export.sync_leads(conn, target="xlsx", path=str(out))
    assert stats["target"] == "xlsx"
    assert out.exists()


def test_sync_leads_hubspot_no_token(conn):
    _seed(conn)
    stats = export.sync_leads(conn, target="hubspot")
    # One qualified lead, token absent -> 0 pushed, configured False.
    assert stats["target"] == "hubspot"
    assert stats["pushed"] == 0
    assert stats["configured"] is False
    assert stats["total"] == 1


def test_sync_leads_unknown_target(conn):
    _seed(conn)
    stats = export.sync_leads(conn, target="salesforce")
    assert stats["rows"] == 0
    assert "error" in stats
