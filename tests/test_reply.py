"""Offline tests for prospector.reply (response management).

No live network, no live LLM. We monkeypatch ``prospector.llm.json_complete`` (sentiment
classification) and ``prospector.llm.complete`` (draft generation), seed an in-memory
SQLite db with a lead + message, and assert that ingest_reply persists a reply
with sentiment + draft, marks the message replied, moves the lead to "replied",
and never leaks an em/en-dash into the draft.
"""

from __future__ import annotations

import prospector.reply as reply_mod
from prospector import db, llm
from prospector.reply import classify_reply, draft_reply, ingest_reply, strip_dashes


# --------------------------------------------------------------------------
# db fixture: an in-memory connection seeded with one lead + one message
# --------------------------------------------------------------------------
def _seed(conn):
    icp_id = db.upsert_icp(conn, "default", {"titles": ["VP Sales"]})
    company_id = db.upsert_company(conn, {
        "name": "Acme Robotics", "domain": "acme.example",
        "industry": "proptech", "hq_geo": "Riyadh",
    })
    contact_id = db.upsert_contact(conn, {
        "company_id": company_id, "name": "Layla Haddad",
        "title": "VP Sales", "language": "en",
    })
    lead_id = db.upsert_lead(conn, {
        "company_id": company_id, "contact_id": contact_id, "icp_id": icp_id,
        "score": 80.0, "status": "contacted",
    })
    msg_id = db.insert_message(conn, {
        "lead_id": lead_id, "subject": "Quick idea for Acme",
        "body": "Saw you opened a Riyadh office. Worth a chat?",
        "language": "en", "status": "sent",
    })
    return lead_id, msg_id


# --------------------------------------------------------------------------
# classify_reply
# --------------------------------------------------------------------------
def test_classify_uses_llm_label(monkeypatch):
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {"sentiment": "objection"})
    assert classify_reply("Sounds interesting but it's too expensive") == "objection"


def test_classify_maps_aliases(monkeypatch):
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {"sentiment": "Opt-Out"})
    assert classify_reply("please remove me") == "unsubscribe"


def test_classify_unknown_label_falls_back(monkeypatch):
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {"sentiment": "purple"})
    assert classify_reply("hello") == "neutral"


def test_classify_llm_error_falls_back(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("llm down")
    monkeypatch.setattr(llm, "json_complete", boom)
    assert classify_reply("anything") == "neutral"


def test_classify_empty_is_neutral(monkeypatch):
    # must not even call the llm on empty input
    def boom(*a, **k):
        raise AssertionError("llm should not be called on empty text")
    monkeypatch.setattr(llm, "json_complete", boom)
    assert classify_reply("") == "neutral"
    assert classify_reply("   ") == "neutral"


def test_classify_honors_unsubscribe_offline(monkeypatch):
    """An explicit opt-out must be honored even when the LLM is offline (frequent
    the LLM is offline), so the do-not-contact suppression is never silently missed.
    Compliance-critical; this is a deterministic keyword floor, no LLM needed."""
    def boom(*a, **k):
        raise RuntimeError("offline")
    monkeypatch.setattr(llm, "json_complete", boom)
    assert classify_reply("No thanks, please remove me and unsubscribe me") == "unsubscribe"
    assert classify_reply("STOP emailing me") == "unsubscribe"
    assert classify_reply("Merci de me desabonner de votre liste") == "unsubscribe"
    # A genuine non-opt-out reply is NOT falsely flagged (falls back to neutral).
    assert classify_reply("Sounds good, can you send pricing?") == "neutral"


def test_classify_unsubscribe_overrides_a_missed_llm_label(monkeypatch):
    """Even if the LLM mislabels an explicit opt-out as neutral, the keyword
    floor still classifies it unsubscribe (never downgrade a real opt-out)."""
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {"sentiment": "neutral"})
    assert classify_reply("Please unsubscribe me from this list") == "unsubscribe"


# --------------------------------------------------------------------------
# strip_dashes
# --------------------------------------------------------------------------
def test_strip_dashes_removes_em_and_en():
    out = strip_dashes("Hello — world, range 10–20, co−op")
    assert "—" not in out and "–" not in out and "−" not in out


def test_strip_dashes_handles_none():
    assert strip_dashes(None) == ""


# --------------------------------------------------------------------------
# draft_reply
# --------------------------------------------------------------------------
def test_draft_strips_dashes(monkeypatch):
    # The model returns text containing an em-dash; draft must come back clean.
    monkeypatch.setattr(
        llm, "complete",
        lambda *a, **k: "Great to hear from you — let's find 15 minutes this week.",
    )
    out = draft_reply("Yes, interested!", sentiment="positive")
    assert "—" not in out and "–" not in out
    assert out  # non-empty


def test_draft_unsubscribe_llm_error_uses_fallback(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("llm down")
    monkeypatch.setattr(llm, "complete", boom)
    out = draft_reply("take me off your list", sentiment="unsubscribe", language="en")
    assert "removed" in out.lower()
    assert "—" not in out and "–" not in out


def test_draft_fallback_language_fr(monkeypatch):
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "")  # empty -> fallback
    out = draft_reply("Oui", sentiment="positive", language="fr")
    assert "—" not in out and "–" not in out
    assert out.strip()  # a non-empty French fallback


def test_draft_language_from_lead(monkeypatch):
    captured = {}

    def fake_complete(prompt, *, system=None, **k):
        captured["prompt"] = prompt
        return "Reponse."
    monkeypatch.setattr(llm, "complete", fake_complete)
    draft_reply("Bonjour", lead={"contact_language": "fr"}, sentiment="neutral")
    assert "French" in captured["prompt"]


# --------------------------------------------------------------------------
# ingest_reply (end-to-end persistence)
# --------------------------------------------------------------------------
def test_ingest_reply_persists_and_marks(monkeypatch):
    conn = db.init_db(":memory:")
    lead_id, msg_id = _seed(conn)

    # Sentiment = objection (an engaged sentiment), draft contains an em-dash.
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {"sentiment": "objection"})
    monkeypatch.setattr(
        llm, "complete",
        lambda *a, **k: "Totally fair — pricing flexes with scope. Quick call?",
    )

    reply_id = ingest_reply(conn, message_id=msg_id, lead_id=lead_id,
                            text="Interesting, but the price seems high.")

    # reply row persisted with sentiment + a dash-free draft + pending status
    row = conn.execute("SELECT * FROM replies WHERE id=?", (reply_id,)).fetchone()
    assert row is not None
    assert row["sentiment"] == "objection"
    assert row["draft_status"] == "pending"
    assert row["lead_id"] == lead_id and row["message_id"] == msg_id
    draft = row["draft_reply"]
    assert draft and draft.strip()
    assert "—" not in draft and "–" not in draft and "−" not in draft

    # message marked replied with the sentiment
    msg = conn.execute("SELECT replied, reply_sentiment FROM messages WHERE id=?",
                       (msg_id,)).fetchone()
    assert msg["replied"] == 1
    assert msg["reply_sentiment"] == "objection"

    # engaged sentiment -> lead moved to "replied"
    lead = db.get_lead(conn, lead_id)
    assert lead["status"] == "replied"

    conn.close()


def test_ingest_negative_does_not_advance_lead(monkeypatch):
    conn = db.init_db(":memory:")
    lead_id, msg_id = _seed(conn)

    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {"sentiment": "negative"})
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "Understood, no problem at all.")

    ingest_reply(conn, message_id=msg_id, lead_id=lead_id, text="Not interested, thanks.")

    # message still marked replied (with negative), but lead NOT advanced to replied
    msg = conn.execute("SELECT replied, reply_sentiment FROM messages WHERE id=?",
                       (msg_id,)).fetchone()
    assert msg["replied"] == 1 and msg["reply_sentiment"] == "negative"
    lead = db.get_lead(conn, lead_id)
    assert lead["status"] == "contacted"  # unchanged

    conn.close()


def test_ingest_without_message_or_lead(monkeypatch):
    # ingest should work for an orphan reply (no message_id, no lead_id)
    conn = db.init_db(":memory:")
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {"sentiment": "positive"})
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "Wonderful, let's talk.")

    reply_id = ingest_reply(conn, text="Yes please!")
    row = conn.execute("SELECT * FROM replies WHERE id=?", (reply_id,)).fetchone()
    assert row["sentiment"] == "positive"
    assert row["message_id"] is None and row["lead_id"] is None
    assert row["draft_reply"].strip()
    conn.close()


def test_ingest_offline_no_llm_is_soft(monkeypatch):
    # Both LLM entry points blow up (simulating no network/key): ingest still
    # persists a row with neutral sentiment and a non-empty fallback draft.
    conn = db.init_db(":memory:")
    lead_id, msg_id = _seed(conn)

    def boom(*a, **k):
        raise RuntimeError("offline")
    monkeypatch.setattr(llm, "json_complete", boom)
    monkeypatch.setattr(llm, "complete", boom)

    reply_id = ingest_reply(conn, message_id=msg_id, lead_id=lead_id,
                            text="Hi there, tell me more.")
    row = conn.execute("SELECT sentiment, draft_reply FROM replies WHERE id=?",
                       (reply_id,)).fetchone()
    assert row["sentiment"] == "neutral"
    assert row["draft_reply"].strip()
    assert "—" not in row["draft_reply"]
    conn.close()


def test_module_constants():
    assert reply_mod.DEFAULT_SENTIMENT == "neutral"
    assert set(reply_mod.SENTIMENTS) == {
        "positive", "neutral", "negative", "objection", "unsubscribe", "ooo"
    }
