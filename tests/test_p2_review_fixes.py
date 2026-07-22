"""Regression tests for the confirmed Phase 2 adversarial-review findings.

  F1 sequences stop on ANY reply (negative/neutral/ooo), not only engaged
  F2 start_job is single-flight even for followups (icp_id NULL) via a lock
  F4 draft gate also honors a suppressed company DOMAIN (contact-less leads)
  F5 A/B loop closes: generation exploits the learned best_variant
  F7 cadence advancement follows the configured order (handles gaps)
  F8 suppress_lead falls back to the company domain when no contact email
  F9 is_suppressed matches subdomains of a suppressed domain
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from prospector import db, icp as icp_mod, outreach, sequences


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    monkeypatch.setattr("prospector.llm.json_complete",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    return db.init_db(dbpath)


def _lead(conn, status="contacted", email=None, website=None):
    icp_id = db.upsert_icp(conn, "X", icp_mod.default_icp("X", industries=["saas"]))
    cid = db.upsert_company(conn, {"name": "Acme", "website": website, "source": "t"})
    contact_id = None
    if email:
        db.upsert_contact(conn, {"company_id": cid, "name": "CEO", "email": email})
        contact_id = db.get_contacts(conn, cid)[0]["id"]
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Acme raises", "strength": 0.9})
    return db.upsert_lead(conn, {"company_id": cid, "contact_id": contact_id,
                                 "icp_id": icp_id, "score": 80, "top_signal_id": sid,
                                 "status": status})


def _sent(conn, lead_id, step, days_ago, replied=0):
    when = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
    mid = db.insert_message(conn, {"lead_id": lead_id, "channel": "email", "step": step,
                                   "subject": "Hi", "body": "B", "status": "sent"})
    db.update_message(conn, mid, sent_at=when, replied=replied)
    return mid


def _draft_fn():
    calls = []

    def fn(conn, lead_id, *, channel="email", step=1, variant=None, learnings=None, **k):
        calls.append(step)
        db.insert_message(conn, {"lead_id": lead_id, "channel": channel, "step": step,
                                 "subject": "f", "body": "b", "status": "draft"})
        return 1
    return fn, calls


# --- F1 stop on any reply --------------------------------------------------

def test_no_followup_when_last_message_got_a_reply(conn):
    lead_id = _lead(conn, status="contacted")
    _sent(conn, lead_id, step=1, days_ago=5, replied=1)     # a 'no'/neutral/ooo reply
    fn, calls = _draft_fn()
    assert sequences.run_followups(conn, draft_fn=fn)["drafted"] == 0
    assert calls == []


# --- F7 cadence ordering (gaps) --------------------------------------------

def test_followup_uses_cadence_order_not_increment(conn):
    lead_id = _lead(conn, status="contacted")
    _sent(conn, lead_id, step=2, days_ago=30)
    cadence = [{"step": 1, "channel": "email", "day_offset": 0},
               {"step": 2, "channel": "email", "day_offset": 3},
               {"step": 5, "channel": "linkedin", "day_offset": 7}]
    fn, calls = _draft_fn()
    sequences.run_followups(conn, cadence=cadence, draft_fn=fn)
    assert calls == [5]                                     # first step > 2


# --- F9 subdomain suppression ----------------------------------------------

def test_is_suppressed_matches_subdomain(conn):
    db.add_suppression(conn, "acme.com", kind="domain")
    assert db.is_suppressed(conn, "ceo@mail.acme.com") is True
    assert db.is_suppressed(conn, "ceo@notacme.com") is False


# --- F8 suppress_lead domain fallback --------------------------------------

def test_suppress_lead_falls_back_to_domain(conn):
    lead_id = _lead(conn, email=None, website="https://acme.com")  # contact-less
    assert db.suppress_lead(conn, lead_id, reason="manual") is True
    assert db.is_suppressed(conn, "anyone@acme.com") is True


# --- F4 draft gate honors domain suppression -------------------------------

def test_draft_refused_when_company_domain_suppressed(conn):
    lead_id = _lead(conn, email=None, website="https://acme.com")
    db.add_suppression(conn, "acme.com", kind="domain")
    with pytest.raises(outreach.SuppressedError):
        outreach.draft_for_lead(conn, lead_id, channel="email")


# --- F5 A/B exploit the learned winner -------------------------------------

def test_choose_variant_exploits_best(monkeypatch):
    # exploit when lead_id % 4 != 0, explore (parity) otherwise
    assert outreach._choose_variant(2, {"best_variant": "B"}) == "B"
    assert outreach._choose_variant(4, {"best_variant": "B"}) == outreach._variant_for(4)
    assert outreach._choose_variant(2, None) == outreach._variant_for(2)


def test_draft_uses_choose_variant(conn):
    lead_id = _lead(conn, email="ceo@acme.com")
    learn = {"best_variant": "B"}
    outreach.draft_for_lead(conn, lead_id, channel="email", learnings=learn)
    expected = outreach._choose_variant(lead_id, learn)
    assert db.list_messages(conn, lead_id=lead_id)[0]["variant"] == expected


# --- F2 followups single-flight (sequential dedup proves active_job covers it)

def test_start_job_dedups_followups(conn, monkeypatch):
    from prospector import jobs
    existing = db.create_job(conn, "followups")              # queued, icp_id NULL
    before = len(db.list_jobs(conn))
    jid = jobs.start_job("followups", search_fn=lambda *a, **k: [],
                         db_path=db.config.DB_PATH)
    assert jid == existing
    assert len(db.list_jobs(conn)) == before
