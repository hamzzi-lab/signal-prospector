from openpyxl import load_workbook
import pytest

from prospector import db, export


@pytest.fixture
def conn():
    connection = db.init_db(":memory:")
    yield connection
    connection.close()


def test_bjs_export_columns_cover_requested_lead_contract():
    required = {
        "company", "website", "contact", "title", "linkedin", "email",
        "service_requirement", "buying_intent_signal", "evidence_url",
        "signal_date", "qualification_score", "qualification_reason",
    }
    assert required.issubset(set(export.COLUMNS))


def test_bjs_export_maps_signal_evidence_and_contact_links(conn, tmp_path):
    icp_id = db.upsert_icp(conn, "BJS test", {"titles": ["CEO"]})
    company_id = db.upsert_company(conn, {
        "name": "Example Corp", "website": "https://example.com",
        "domain": "example.com", "industry": "software", "source": "test",
    })
    contact_id = db.upsert_contact(conn, {
        "company_id": company_id, "name": "Alex Example", "title": "CEO",
        "linkedin_url": "https://linkedin.com/in/example",
        "email": "alex@example.com", "email_status": "verified", "source": "test",
    })
    signal_id = db.insert_signal(conn, {
        "company_id": company_id, "kind": "procurement",
        "title": "Published RFP for website redesign",
        "summary": "Seeking an implementation partner",
        "url": "https://example.com/rfp", "signal_date": "2026-12-15",
        "source": "test", "strength": 0.95,
    })
    db.upsert_lead(conn, {
        "company_id": company_id, "contact_id": contact_id, "icp_id": icp_id,
        "score": 91.2, "top_signal_id": signal_id,
        "reason": "Recent procurement evidence; title match: CEO",
    })
    path = tmp_path / "bjs.xlsx"
    export.export_xlsx(conn, str(path))
    ws = load_workbook(path, read_only=True).active
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    values = list(next(rows))
    row = dict(zip(header, values))
    assert row["website"] == "https://example.com"
    assert row["linkedin"] == "https://linkedin.com/in/example"
    assert row["evidence_url"] == "https://example.com/rfp"
    assert row["signal_date"] == "2026-12-15"
    assert row["service_requirement"] == "Seeking an implementation partner"
    assert row["buying_intent_signal"] == "Published RFP for website redesign"
    assert row["qualification_score"] != "n/a"
    assert row["qualification_reason"] != "n/a"
