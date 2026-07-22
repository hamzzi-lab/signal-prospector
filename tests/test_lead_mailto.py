"""One-click 'Compose in email' (mailto:) action on a draft (the 'contacter' step).

Outbound is draft-first and SMTP auto-send is gated, so a user without SMTP needs
a way to act on a ready draft. A mailto: link pre-filled with the contact's email,
subject and body lets them contact the prospect in their own mail client in one
click. No SMTP required.
"""

from __future__ import annotations

from urllib.parse import quote

import pytest

from prospector import db
from prospector.web.app import create_app


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(db.config, "DB_PATH", str(tmp_path / "prospector.db"))
    conn = db.init_db(str(tmp_path / "prospector.db"))
    cid = db.upsert_company(conn, {"name": "Acme", "website": "https://acme.com"})
    ct = db.upsert_contact(conn, {"company_id": cid, "name": "Sara Khan", "title": "CEO",
                                  "email": "sara@acme.com", "email_status": "verified"})
    lid = db.upsert_lead(conn, {"company_id": cid, "contact_id": ct, "score": 80})
    db.insert_message(conn, {"lead_id": lid, "channel": "email",
                             "subject": "Quick note for Acme",
                             "body": "Hi Sara,\n\nWorth a quick chat?", "status": "draft"})
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client(), lid


def test_email_draft_has_mailto_compose_link(client):
    cl, lid = client
    body = cl.get(f"/lead/{lid}").get_data(as_text=True)
    assert "mailto:sara@acme.com" in body
    # subject + body are URL-encoded into the link
    assert quote("Quick note for Acme") in body
    assert quote("Worth a quick chat?") in body


def test_no_mailto_without_contact_email(monkeypatch, tmp_path):
    monkeypatch.setattr(db.config, "DB_PATH", str(tmp_path / "g.db"))
    conn = db.init_db(str(tmp_path / "g.db"))
    cid = db.upsert_company(conn, {"name": "Ghost"})
    ct = db.upsert_contact(conn, {"company_id": cid, "name": "No One"})  # no email
    lid = db.upsert_lead(conn, {"company_id": cid, "contact_id": ct, "score": 50})
    db.insert_message(conn, {"lead_id": lid, "channel": "email", "subject": "x",
                             "body": "y", "status": "draft"})
    app = create_app()
    app.config.update(TESTING=True)
    body = app.test_client().get(f"/lead/{lid}").get_data(as_text=True)
    assert "mailto:" not in body
