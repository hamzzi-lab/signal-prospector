"""Pagination (P3.6): leads/signals lists truncated silently at the limit. Add
offset + counts so large campaigns are fully browsable, not cut off.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod
from prospector.web.app import create_app


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def _seed_leads(conn, scores):
    icp_id = db.upsert_icp(conn, "X", icp_mod.default_icp("X", industries=["saas"]))
    for i, sc in enumerate(scores):
        cid = db.upsert_company(conn, {"name": f"Co{i}", "source": "t"})
        db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": sc,
                              "status": "qualified"})
    return icp_id


def test_list_leads_offset(conn):
    _seed_leads(conn, [90, 80, 70])
    page1 = db.list_leads(conn, limit=2, offset=0)
    page2 = db.list_leads(conn, limit=2, offset=2)
    assert [l["score"] for l in page1] == [90, 80]
    assert [l["score"] for l in page2] == [70]


def test_count_leads(conn):
    _seed_leads(conn, [90, 80, 40])
    assert db.count_leads(conn) == 3
    assert db.count_leads(conn, min_score=50) == 2
    assert db.count_leads(conn, status="qualified") == 3


def test_get_signals_offset_and_count(conn):
    cid = db.upsert_company(conn, {"name": "Acme", "source": "t"})
    for i in range(3):
        db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                "title": f"e{i}", "url": f"https://n/{i}",
                                "strength": 0.5})
    assert db.count_signals(conn) == 3
    assert len(db.get_signals(conn, limit=2, offset=0)) == 2
    assert len(db.get_signals(conn, limit=2, offset=2)) == 1


def _client():
    app = create_app(); app.config.update(TESTING=True)
    return app.test_client()


def test_leads_page_param_does_not_500(conn):
    _seed_leads(conn, [90, 80])
    assert _client().get("/leads?page=2").status_code == 200
    assert _client().get("/leads?page=abc").status_code == 200      # junk -> page 1


def test_leads_shows_total(conn):
    _seed_leads(conn, [90, 80, 70])
    body = _client().get("/leads").data.decode().lower()
    assert "of 3" in body or "3 lead" in body
