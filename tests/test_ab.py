"""A/B variant population at draft time (P2.2).

optimize() already computes by_variant + best_variant, but nothing set a variant,
so the learned dimension was always empty. Step-1 drafts now get an A/B tag, with
B reframed, so the existing optimization loop actually has something to learn.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod, outreach


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    # force the offline fallback so no network is needed
    monkeypatch.setattr("prospector.llm.json_complete",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    return db.init_db(dbpath)


def _lead(conn):
    icp_id = db.upsert_icp(conn, "X", icp_mod.default_icp("X", industries=["saas"]))
    cid = db.upsert_company(conn, {"name": "Acme", "source": "t"})
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Acme raises", "strength": 0.9})
    return db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": 80,
                                 "top_signal_id": sid, "status": "qualified"})


def test_variant_for_is_balanced_parity():
    assert outreach._variant_for(2) != outreach._variant_for(3)
    assert outreach._variant_for(2) == outreach._variant_for(4)
    assert outreach._variant_for(2) in ("A", "B")


def test_step1_draft_gets_ab_variant(conn):
    lead_id = _lead(conn)
    mid = outreach.draft_for_lead(conn, lead_id, channel="email")
    msg = db.list_messages(conn, lead_id=lead_id)[0]
    assert msg["variant"] in ("A", "B")


def test_sequence_angle_not_overridden_by_ab(conn):
    lead_id = _lead(conn)
    # a follow-up (step 2) keeps its sequence angle, not an A/B tag
    mid = outreach.draft_for_lead(conn, lead_id, channel="email", step=2,
                                  variant="follow_up_value")
    msg = db.list_messages(conn, lead_id=lead_id)[0]
    assert msg["variant"] == "follow_up_value"


def test_build_prompt_variant_b_reframes():
    p = outreach.build_system_prompt(channel="email", language="en", step=1, angle="B")
    assert "outcome" in p.lower() or "value" in p.lower()


def test_optimize_learns_variant_once_tagged(conn):
    lead_id = _lead(conn)
    # 3 sent A messages (min_sample), one replied -> A is the winner
    for i in range(3):
        mid = db.insert_message(conn, {"lead_id": lead_id, "channel": "email",
                                       "subject": "s", "body": "b", "status": "sent",
                                       "variant": "A"})
        if i == 0:
            db.update_message(conn, mid, replied=1, reply_sentiment="positive")
    from prospector import campaign
    summary = campaign.optimize(conn, min_sample=3)
    variants = [v["key"] for v in summary["by_variant"]]
    assert "A" in variants
