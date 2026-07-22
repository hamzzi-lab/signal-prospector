"""Production hardening (P1.1/P1.2).

  * init_db sets synchronous=NORMAL (safe under WAL, far fewer fsyncs);
  * the outreach draft path accepts a bounded `timeout` so the web /draft route
    cannot freeze a request thread for ~3x60s on a slow DeepSeek;
  * the web /draft route passes a bounded timeout.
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


def test_init_db_synchronous_normal(conn):
    # PRAGMA synchronous: 1 == NORMAL
    assert conn.execute("PRAGMA synchronous").fetchone()[0] == 1


def test_generate_message_threads_timeout(monkeypatch):
    from prospector import llm, outreach
    seen = {}

    def fake_json_complete(prompt, *, system=None, timeout=60, **k):
        seen["timeout"] = timeout
        return {"subject": "Hi", "body": "Hello there from Prospector testing harness."}

    monkeypatch.setattr(llm, "json_complete", fake_json_complete)
    outreach.generate_message({"company_name": "Acme", "signal_kind": "funding"},
                              channel="email", timeout=42)
    assert seen["timeout"] == 42


def test_web_draft_uses_bounded_timeout(conn, monkeypatch):
    icp_id = db.upsert_icp(conn, "X", icp_mod.default_icp("X", industries=["saas"]))
    cid = db.upsert_company(conn, {"name": "Acme", "source": "t"})
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Acme raises", "strength": 0.9})
    lead_id = db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": 80,
                                    "top_signal_id": sid, "status": "qualified"})
    seen = {}
    monkeypatch.setattr("prospector.outreach.draft_for_lead",
                        lambda conn, lid, **k: seen.update(k) or 1)
    app = create_app()
    app.config.update(TESTING=True)
    app.test_client().post(f"/lead/{lead_id}/draft", data={"channel": "email"})
    assert "timeout" in seen and 0 < seen["timeout"] <= 60
