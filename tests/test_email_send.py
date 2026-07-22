"""Optional SMTP send (P2.4). Draft-first stays default: sending only when
EMAIL_AUTOSEND=1 AND SMTP is configured. Open-tracking (needs HTML email) and
IMAP reply polling (needs a dedicated inbox) remain operator-gated.
"""

from __future__ import annotations

import sys
import types

import pytest

from prospector import config, email_send


def test_can_send_off_by_default(monkeypatch):
    monkeypatch.setattr(config, "EMAIL_AUTOSEND", False)
    assert email_send.can_send() is False


def test_can_send_requires_smtp(monkeypatch):
    monkeypatch.setattr(config, "EMAIL_AUTOSEND", True)
    monkeypatch.setattr(config, "SMTP_HOST", "")
    assert email_send.can_send() is False


def test_send_raises_when_not_configured(monkeypatch):
    monkeypatch.setattr(config, "EMAIL_AUTOSEND", False)
    with pytest.raises(email_send.EmailNotConfigured):
        email_send.send("a@b.com", "Hi", "Body")


def test_send_uses_smtp_when_configured(monkeypatch):
    monkeypatch.setattr(config, "EMAIL_AUTOSEND", True)
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.example.com")
    monkeypatch.setattr(config, "SMTP_PORT", 587)
    monkeypatch.setattr(config, "SMTP_USER", "me@example.com")
    monkeypatch.setattr(config, "SMTP_PASSWORD", "secret")
    monkeypatch.setattr(config, "SMTP_FROM", "me@example.com")

    sent = {}

    class _FakeSMTP:
        def __init__(self, host, port, timeout=30):
            sent["host"] = host
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def starttls(self):
            sent["tls"] = True
        def login(self, u, p):
            sent["login"] = u
        def send_message(self, msg):
            sent["to"] = msg["To"]
            sent["subject"] = msg["Subject"]

    fake = types.ModuleType("smtplib")
    fake.SMTP = _FakeSMTP
    monkeypatch.setitem(sys.modules, "smtplib", fake)

    assert email_send.send("client@acme.com", "Quick note", "Hello there") is True
    assert sent["to"] == "client@acme.com"
    assert sent["subject"] == "Quick note"
    assert sent["login"] == "me@example.com"


def test_send_rejects_bad_recipient(monkeypatch):
    monkeypatch.setattr(config, "EMAIL_AUTOSEND", True)
    monkeypatch.setattr(config, "SMTP_HOST", "smtp.example.com")
    monkeypatch.setattr(config, "SMTP_USER", "me@example.com")
    monkeypatch.setattr(config, "SMTP_PASSWORD", "secret")
    with pytest.raises(ValueError):
        email_send.send("not-an-email", "Hi", "Body")


def test_web_send_email_gated_when_off(monkeypatch, tmp_path):
    from prospector import db, icp as icp_mod
    from prospector.web.app import create_app
    dbpath = str(tmp_path / "g.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    monkeypatch.setattr(config, "EMAIL_AUTOSEND", False)
    conn = db.init_db(dbpath)
    icp_id = db.upsert_icp(conn, "X", icp_mod.default_icp("X", industries=["saas"]))
    cid = db.upsert_company(conn, {"name": "Acme", "source": "t"})
    db.upsert_contact(conn, {"company_id": cid, "name": "CEO", "email": "c@acme.com"})
    ct = db.get_contacts(conn, cid)[0]
    lead_id = db.upsert_lead(conn, {"company_id": cid, "contact_id": ct["id"],
                                    "icp_id": icp_id, "score": 80, "status": "qualified"})
    mid = db.insert_message(conn, {"lead_id": lead_id, "channel": "email",
                                   "subject": "Hi", "body": "B", "status": "approved"})
    app = create_app(); app.config.update(TESTING=True)
    body = app.test_client().post(f"/message/{mid}/send-email",
                                  data={"lead_id": str(lead_id)},
                                  follow_redirects=True).data.decode().lower()
    assert "flash-error" in body or "off" in body
    assert db.get_message(conn, mid)["status"] == "approved"   # not sent
