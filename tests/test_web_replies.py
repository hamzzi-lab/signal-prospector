"""Browser reply ingestion (P0.6).

With no email integration yet, pasting a prospect's reply is the primary way a
reply enters the system, and it was CLI-only. These tests pin the route that
makes the reply-management half reachable from the browser:

  * /replies shows an ingest form (lead dropdown + textarea);
  * POST /replies/ingest classifies + drafts a reply and flashes the sentiment;
  * empty text is rejected (no row created);
  * the real (offline) path persists a replies row with its draft.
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
    cid = db.upsert_company(conn, {"name": "Acme", "source": "t"})
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Acme raises", "strength": 0.9})
    lead_id = db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": 80,
                                    "top_signal_id": sid, "status": "contacted"})
    return conn, lead_id


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_replies_page_has_ingest_form(seeded):
    body = _client().get("/replies").data.decode()
    assert 'action="/replies/ingest"' in body
    assert 'name="text"' in body


def test_ingest_route_calls_and_flashes(seeded, monkeypatch):
    conn, lead_id = seeded
    calls = {}

    def fake_ingest(conn, *, lead_id=None, message_id=None, text="", channel="email"):
        calls.update(lead_id=lead_id, text=text)
        rid = db.insert_reply(conn, {"lead_id": lead_id, "text": text,
                                     "sentiment": "positive", "draft_reply": "thanks",
                                     "draft_status": "pending"})
        return rid

    monkeypatch.setattr("prospector.reply.ingest_reply", fake_ingest)
    body = _client().post("/replies/ingest",
                          data={"lead_id": str(lead_id), "text": "Sounds great, let's talk"},
                          follow_redirects=True).data.decode().lower()
    assert calls["text"] == "Sounds great, let's talk"
    assert calls["lead_id"] == lead_id
    assert "flash-success" in body


def test_ingest_requires_text(seeded, monkeypatch):
    called = []
    monkeypatch.setattr("prospector.reply.ingest_reply",
                        lambda *a, **k: called.append(1) or 1)
    conn, lead_id = seeded
    body = _client().post("/replies/ingest", data={"lead_id": str(lead_id), "text": "  "},
                          follow_redirects=True).data.decode().lower()
    assert called == []
    assert "flash-error" in body


def test_ingest_real_path_persists_row(seeded, monkeypatch):
    conn, lead_id = seeded
    # keep it offline + deterministic: stub the LLM-backed steps
    monkeypatch.setattr("prospector.reply.classify_reply", lambda text: "positive")
    monkeypatch.setattr("prospector.reply.draft_reply", lambda *a, **k: "Happy to help.")
    _client().post("/replies/ingest",
                   data={"lead_id": str(lead_id), "text": "Yes please"},
                   follow_redirects=True)
    replies = db.list_replies(conn)
    assert len(replies) == 1
    assert replies[0]["sentiment"] == "positive"
    assert "Happy to help." in (replies[0]["draft_reply"] or "")
