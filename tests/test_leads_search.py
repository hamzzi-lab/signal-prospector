"""Server-side text search + sort on the Leads list (P5.4 functional core).

Mirrors the Companies directory search: a ?q= text filter (company/contact fields,
ANDed terms) and a ?sort= column, both testable at the db layer + via the route.
"""

from __future__ import annotations

import pytest

from prospector import db
from prospector.web.app import create_app


@pytest.fixture
def memdb():
    return db.init_db(":memory:")


def _seed(conn):
    icp = db.upsert_icp(conn, "I", {"titles": ["CMO"]})
    a = db.upsert_company(conn, {"name": "Kinan", "industry": "real estate"})
    ca = db.upsert_contact(conn, {"company_id": a, "name": "Rami Tayyib",
                                  "title": "Marketing Director", "email": "rami@kinan.example"})
    db.upsert_lead(conn, {"company_id": a, "contact_id": ca, "icp_id": icp,
                          "score": 40, "status": "new"})
    b = db.upsert_company(conn, {"name": "Acme Health", "industry": "healthcare"})
    cb = db.upsert_contact(conn, {"company_id": b, "name": "Dana Lee", "title": "CFO"})
    db.upsert_lead(conn, {"company_id": b, "contact_id": cb, "icp_id": icp,
                          "score": 90, "status": "qualified"})
    return icp


def test_list_leads_text_search_matches_contact_title(memdb):
    _seed(memdb)
    rows = db.list_leads(memdb, q="marketing")
    assert [r["company_name"] for r in rows] == ["Kinan"]
    assert db.count_leads(memdb, q="marketing") == 1


def test_list_leads_search_terms_anded(memdb):
    _seed(memdb)
    assert db.list_leads(memdb, q="kinan healthcare") == []


def test_list_leads_sort_by_company(memdb):
    _seed(memdb)
    rows = db.list_leads(memdb, sort="company")
    assert [r["company_name"] for r in rows] == ["Acme Health", "Kinan"]
    # default sort stays score-desc
    assert [r["company_name"] for r in db.list_leads(memdb)] == ["Acme Health", "Kinan"]
    assert db.list_leads(memdb)[0]["score"] == 90


def test_leads_route_search_and_sort(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    _seed(conn)
    app = create_app()
    app.config.update(TESTING=True)
    client = app.test_client()
    body = client.get("/leads?q=marketing").get_data(as_text=True)
    assert "Kinan" in body and "Acme Health" not in body
    assert 'name="q"' in body                         # search box present
