"""Token-guarded inbound reply webhook (P5.3, the buildable half).

Lets an email provider's inbound-parse (or any integration) POST a prospect's
reply so it is classified, drafted and threaded to the right lead automatically,
closing the outbound -> reply -> optimize loop without a human pasting it.

Security: the endpoint is DISABLED unless PROSPECTOR_WEBHOOK_TOKEN is set, and then
requires a matching token. Offline: the reply classifier/drafter are heuristic
(no LLM needed); DB is a temp sqlite.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod, config
from prospector.web.app import create_app


@pytest.fixture
def seeded(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    icp_id = db.upsert_icp(conn, "KSA", icp_mod.default_icp("KSA"))
    cid = db.upsert_company(conn, {"name": "Acme", "source": "t"})
    ct = db.upsert_contact(conn, {"company_id": cid, "name": "Sara Khan",
                                  "title": "CEO", "email": "sara@acme.com"})
    lead_id = db.upsert_lead(conn, {"company_id": cid, "contact_id": ct, "icp_id": icp_id,
                                    "score": 80, "status": "contacted"})
    return conn, lead_id


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def _replies(conn):
    return conn.execute("SELECT * FROM replies ORDER BY id").fetchall()


def test_webhook_disabled_without_token(seeded, monkeypatch):
    monkeypatch.setattr(config, "WEBHOOK_TOKEN", "")
    r = _client().post("/webhook/reply", json={"text": "yes", "from": "sara@acme.com"})
    assert r.status_code == 503


def test_webhook_rejects_wrong_token(seeded, monkeypatch):
    monkeypatch.setattr(config, "WEBHOOK_TOKEN", "s3cret")
    r = _client().post("/webhook/reply?token=nope",
                       json={"text": "yes", "from": "sara@acme.com"})
    assert r.status_code == 401
    conn, _ = seeded
    assert _replies(conn) == []


def test_webhook_rejects_empty_text(seeded, monkeypatch):
    monkeypatch.setattr(config, "WEBHOOK_TOKEN", "s3cret")
    r = _client().post("/webhook/reply?token=s3cret", json={"from": "sara@acme.com"})
    assert r.status_code == 400


def test_webhook_threads_by_email_and_marks_lead_replied(seeded, monkeypatch):
    conn, lead_id = seeded
    monkeypatch.setattr(config, "WEBHOOK_TOKEN", "s3cret")
    r = _client().post(
        "/webhook/reply",
        json={"text": "Yes, this is interesting, can we book a call?",
              "from": "Sara Khan <sara@acme.com>"},
        headers={"X-Webhook-Token": "s3cret"},
    )
    assert r.status_code == 201
    payload = r.get_json()
    assert payload["sentiment"]          # classified
    assert payload["reply_id"] > 0
    rows = _replies(conn)
    assert len(rows) == 1
    assert rows[0]["lead_id"] == lead_id   # threaded to Sara's lead by her email
    # an engaging reply moves the lead to 'replied'
    assert db.get_lead(conn, lead_id)["status"] == "replied"


def test_webhook_orphan_reply_when_email_unknown(seeded, monkeypatch):
    conn, _ = seeded
    monkeypatch.setattr(config, "WEBHOOK_TOKEN", "s3cret")
    r = _client().post("/webhook/reply?token=s3cret",
                       json={"text": "not interested, remove me",
                             "from": "stranger@nowhere.com"})
    assert r.status_code == 201
    rows = _replies(conn)
    assert len(rows) == 1
    assert rows[0]["lead_id"] is None      # no matching contact -> orphan, still stored
