"""Faceted internal search over your own companies + contacts (P5.5).

The 'search your prospect database' capability: a text query matches company
name/industry/description/geo OR any contact name/title/email, with industry /
geo / has-email facets, and each result carries contact + email coverage counts.
Offline: in-memory sqlite.
"""

from __future__ import annotations

import pytest

from prospector import db


@pytest.fixture
def memdb():
    return db.init_db(":memory:")


def _seed(conn):
    a = db.upsert_company(conn, {"name": "Kinan", "industry": "real estate",
                                 "hq_geo": "Saudi Arabia", "website": "https://kinan.example"})
    db.upsert_contact(conn, {"company_id": a, "name": "Rami Tayyib",
                             "title": "Marketing Director", "email": "rami@kinan.example",
                             "email_status": "verified", "seniority": "director"})
    b = db.upsert_company(conn, {"name": "Acme Health", "industry": "healthcare",
                                 "hq_geo": "UAE"})
    db.upsert_contact(conn, {"company_id": b, "name": "Dana Lee", "title": "CFO",
                             "email": None, "email_status": "unknown",
                             "seniority": "c_suite"})
    return a, b


def test_search_by_company_name(memdb):
    _seed(memdb)
    res = db.search_companies(memdb, "kinan")
    assert [c["name"] for c in res] == ["Kinan"]
    assert res[0]["contact_count"] == 1
    assert res[0]["email_count"] == 1


def test_search_matches_contact_title(memdb):
    _seed(memdb)
    # "marketing" appears only in a CONTACT title, not company fields
    res = db.search_companies(memdb, "marketing")
    assert any(c["name"] == "Kinan" for c in res)


def test_search_terms_are_anded(memdb):
    _seed(memdb)
    assert db.search_companies(memdb, "kinan healthcare") == []   # no company matches both
    assert [c["name"] for c in db.search_companies(memdb, "real estate")] == ["Kinan"]


def test_facet_industry_and_has_email(memdb):
    _seed(memdb)
    assert [c["name"] for c in db.search_companies(memdb, "", industry="healthcare")] == ["Acme Health"]
    with_email = db.search_companies(memdb, "", has_email=True)
    assert [c["name"] for c in with_email] == ["Kinan"]
    without = db.search_companies(memdb, "", has_email=False)
    assert [c["name"] for c in without] == ["Acme Health"]


def test_empty_query_returns_all_ranked_by_coverage(memdb):
    _seed(memdb)
    res = db.search_companies(memdb, "")
    # company WITH emails ranks before one without
    assert [c["name"] for c in res] == ["Kinan", "Acme Health"]
    # contacts are attached for display
    assert res[0]["contacts"][0]["name"] == "Rami Tayyib"


def test_companies_page_lists_and_searches(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    _seed(conn)
    from prospector.web.app import create_app
    app = create_app()
    app.config.update(TESTING=True)
    client = app.test_client()

    body = client.get("/companies").get_data(as_text=True)
    assert 'name="q"' in body                      # the search box
    assert "Kinan" in body and "Acme Health" in body
    assert "rami@kinan.example" in body             # contact shown

    # a text query that only matches a contact title narrows the list
    narrowed = client.get("/companies?q=marketing").get_data(as_text=True)
    assert "Kinan" in narrowed and "Acme Health" not in narrowed

    # has_email facet
    has = client.get("/companies?has_email=1").get_data(as_text=True)
    assert "Kinan" in has and "Acme Health" not in has
