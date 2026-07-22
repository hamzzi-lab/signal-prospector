"""Automatic multi-step sequences / cadences (P2.1).

Many outreach tools auto-send follow-ups without the user building sequences. The scheduler
drafts the next cadence step for a contacted, not-yet-replied lead once the prior
step's send is old enough, and stops on reply/booked/disqualified.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from prospector import db, icp as icp_mod, sequences


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def _lead(conn, status="contacted"):
    icp_id = db.upsert_icp(conn, "X", icp_mod.default_icp("X", industries=["saas"]))
    cid = db.upsert_company(conn, {"name": "Acme", "source": "t"})
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Acme raises", "strength": 0.9})
    return db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": 80,
                                 "top_signal_id": sid, "status": status})


def _sent_msg(conn, lead_id, step, days_ago):
    when = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
    mid = db.insert_message(conn, {"lead_id": lead_id, "channel": "email",
                                   "step": step, "subject": "Hi", "body": "Hello",
                                   "status": "sent"})
    db.update_message(conn, mid, sent_at=when)
    return mid


def _record_drafts():
    calls = []

    def draft_fn(conn, lead_id, *, channel="email", step=1, variant=None,
                 learnings=None, **k):
        calls.append({"lead_id": lead_id, "channel": channel, "step": step})
        db.insert_message(conn, {"lead_id": lead_id, "channel": channel, "step": step,
                                 "subject": "f", "body": "b", "status": "draft"})
        return 1

    return draft_fn, calls


def test_default_cadence_has_multiple_steps():
    assert len(sequences.DEFAULT_CADENCE) >= 2
    assert sequences.DEFAULT_CADENCE[0]["step"] == 1


def test_followup_drafted_after_gap(conn):
    lead_id = _lead(conn, status="contacted")
    _sent_msg(conn, lead_id, step=1, days_ago=5)
    draft_fn, calls = _record_drafts()
    out = sequences.run_followups(conn, draft_fn=draft_fn)
    assert out["drafted"] == 1
    assert calls[0]["step"] == 2


def test_no_followup_before_gap(conn):
    lead_id = _lead(conn, status="contacted")
    _sent_msg(conn, lead_id, step=1, days_ago=0)     # sent today, too soon
    draft_fn, calls = _record_drafts()
    out = sequences.run_followups(conn, draft_fn=draft_fn)
    assert out["drafted"] == 0
    assert calls == []


def test_no_followup_when_replied(conn):
    lead_id = _lead(conn, status="replied")          # engaged -> stop the sequence
    _sent_msg(conn, lead_id, step=1, days_ago=10)
    draft_fn, calls = _record_drafts()
    out = sequences.run_followups(conn, draft_fn=draft_fn)
    assert out["drafted"] == 0


def test_followup_is_idempotent(conn):
    lead_id = _lead(conn, status="contacted")
    _sent_msg(conn, lead_id, step=1, days_ago=5)
    draft_fn, calls = _record_drafts()
    sequences.run_followups(conn, draft_fn=draft_fn)
    sequences.run_followups(conn, draft_fn=draft_fn)   # second pass: step 2 exists
    assert len(calls) == 1


def test_sequence_exhausts(conn):
    lead_id = _lead(conn, status="contacted")
    last_step = sequences.DEFAULT_CADENCE[-1]["step"]
    _sent_msg(conn, lead_id, step=last_step, days_ago=30)  # final step already sent
    draft_fn, calls = _record_drafts()
    out = sequences.run_followups(conn, draft_fn=draft_fn)
    assert out["drafted"] == 0


def test_outreach_prompt_is_followup_aware():
    from prospector import outreach
    p = outreach.build_system_prompt(channel="email", language="en", step=2)
    assert "follow" in p.lower()


def test_followups_runs_as_a_job(conn, monkeypatch):
    from prospector import jobs
    lead_id = _lead(conn, status="contacted")
    _sent_msg(conn, lead_id, step=1, days_ago=5)
    monkeypatch.setattr(
        "prospector.outreach.draft_for_lead",
        lambda c, l, **k: db.insert_message(c, {
            "lead_id": l, "step": k.get("step", 2), "channel": "email",
            "subject": "f", "body": "b", "status": "draft"}))
    jid = db.create_job(conn, "followups")              # global (no icp)
    jobs.run_job_sync(conn, jid, search_fn=lambda *a, **k: [])
    job = db.get_job(conn, jid)
    assert job["status"] == "done"
    assert job["stats"]["drafted"] == 1
