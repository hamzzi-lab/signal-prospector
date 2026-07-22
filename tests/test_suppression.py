"""Suppression / do-not-contact (P2.5).

An unsubscribe must stop all future outreach to that contact (and disqualify the
lead), and a human must be able to mark a contact DNC. Suppressed contacts are
never drafted again. Also exposes the 'booked' north-star count.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def _lead_with_contact(conn, email="ceo@acme.com"):
    icp_id = db.upsert_icp(conn, "X", icp_mod.default_icp("X", industries=["saas"]))
    cid = db.upsert_company(conn, {"name": "Acme", "website": "https://acme.com",
                                   "source": "t"})
    db.upsert_contact(conn, {"company_id": cid, "name": "The CEO", "title": "CEO",
                             "email": email, "email_status": "verified"})
    contact = db.get_contacts(conn, cid)[0]
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Acme raises", "strength": 0.9})
    lead_id = db.upsert_lead(conn, {"company_id": cid, "contact_id": contact["id"],
                                    "icp_id": icp_id, "score": 80,
                                    "top_signal_id": sid, "status": "qualified"})
    return lead_id


# --- db layer --------------------------------------------------------------

def test_add_and_is_suppressed_email(conn):
    db.add_suppression(conn, "Foo@Acme.com", reason="manual")
    assert db.is_suppressed(conn, "foo@acme.com") is True       # normalized
    assert db.is_suppressed(conn, "bar@acme.com") is False


def test_is_suppressed_by_domain(conn):
    db.add_suppression(conn, "acme.com", kind="domain", reason="manual")
    assert db.is_suppressed(conn, "anyone@acme.com") is True
    assert db.is_suppressed(conn, "x@other.com") is False


def test_suppress_lead_suppresses_contact_email(conn):
    lead_id = _lead_with_contact(conn, "ceo@acme.com")
    db.suppress_lead(conn, lead_id, reason="unsubscribe")
    assert db.is_suppressed(conn, "ceo@acme.com") is True


def test_add_suppression_is_idempotent(conn):
    db.add_suppression(conn, "a@b.com")
    db.add_suppression(conn, "a@b.com")
    assert len(db.list_suppressions(conn)) == 1


# --- reply integration -----------------------------------------------------

def test_unsubscribe_reply_suppresses_and_disqualifies(conn, monkeypatch):
    monkeypatch.setattr("prospector.reply.classify_reply", lambda t: "unsubscribe")
    monkeypatch.setattr("prospector.reply.draft_reply", lambda *a, **k: "Understood, removed.")
    lead_id = _lead_with_contact(conn, "ceo@acme.com")
    from prospector import reply
    reply.ingest_reply(conn, lead_id=lead_id, text="please remove me")
    assert db.get_lead(conn, lead_id)["status"] == "disqualified"
    assert db.is_suppressed(conn, "ceo@acme.com") is True


# --- outreach enforcement --------------------------------------------------

def test_draft_for_lead_refuses_suppressed(conn):
    from prospector import outreach
    lead_id = _lead_with_contact(conn, "ceo@acme.com")
    db.add_suppression(conn, "ceo@acme.com", reason="manual")
    with pytest.raises(outreach.SuppressedError):
        outreach.draft_for_lead(conn, lead_id, channel="email")


# --- web action ------------------------------------------------------------

def test_web_suppress_action(conn):
    from prospector.web.app import create_app
    lead_id = _lead_with_contact(conn, "ceo@acme.com")
    app = create_app(); app.config.update(TESTING=True)
    r = app.test_client().post(f"/lead/{lead_id}/suppress", follow_redirects=True)
    assert r.status_code == 200
    assert db.is_suppressed(conn, "ceo@acme.com") is True
    assert db.get_lead(conn, lead_id)["status"] == "disqualified"


# --- booked north-star -----------------------------------------------------

def test_stats_exposes_booked(conn):
    assert "booked" in db.stats(conn)
