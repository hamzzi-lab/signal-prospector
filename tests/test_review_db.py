"""Regression tests for confirmed review findings in prospector/db.py.

FIX 1: insert_signal must dedup URL-less signals on a NULL-safe natural key so
       hiring/jobchange/news re-runs do not double rows, while still letting
       genuinely distinct URL-less signals create separate rows.
FIX 2: upsert_contact must be enrich-only and never downgrade a verified email
       (or clobber a known linkedin/title) with weaker incoming data.
"""

from __future__ import annotations

import pytest

from prospector import db


@pytest.fixture()
def conn():
    c = db.init_db(":memory:")
    yield c
    c.close()


@pytest.fixture()
def company_id(conn):
    return db.upsert_company(conn, {"name": "Acme Robotics", "domain": "acme.example"})


# ---------------------------------------------------------------------------
# FIX 1 -- URL-less signal dedup / idempotency
# ---------------------------------------------------------------------------
def test_urlless_signal_inserted_twice_is_one_row(conn, company_id):
    data = {
        "company_id": company_id,
        "kind": "hiring",
        "title": "Acme is hiring 5 sales reps",
        "signal_date": "2026-06-01",
        "source": "test",
    }
    first = db.insert_signal(conn, dict(data))
    second = db.insert_signal(conn, dict(data))

    assert first == second
    rows = db.get_signals(conn, company_id=company_id, kind="hiring")
    assert len(rows) == 1


def test_distinct_urlless_signals_create_separate_rows(conn, company_id):
    a = db.insert_signal(conn, {
        "company_id": company_id, "kind": "hiring",
        "title": "Acme is hiring sales reps", "signal_date": "2026-06-01",
    })
    b = db.insert_signal(conn, {
        "company_id": company_id, "kind": "hiring",
        "title": "Acme is hiring engineers", "signal_date": "2026-06-01",
    })

    assert a != b
    assert len(db.get_signals(conn, company_id=company_id, kind="hiring")) == 2


def test_urlless_signal_distinct_by_date(conn, company_id):
    a = db.insert_signal(conn, {
        "company_id": company_id, "kind": "news",
        "title": "Acme opens new office", "signal_date": "2026-05-01",
    })
    b = db.insert_signal(conn, {
        "company_id": company_id, "kind": "news",
        "title": "Acme opens new office", "signal_date": "2026-06-01",
    })

    assert a != b
    assert len(db.get_signals(conn, company_id=company_id, kind="news")) == 2


def test_urlless_dedup_scoped_per_company(conn, company_id):
    other = db.upsert_company(conn, {"name": "Globex", "domain": "globex.example"})
    a = db.insert_signal(conn, {
        "company_id": company_id, "kind": "hiring",
        "title": "Hiring spree", "signal_date": "2026-06-01",
    })
    b = db.insert_signal(conn, {
        "company_id": other, "kind": "hiring",
        "title": "Hiring spree", "signal_date": "2026-06-01",
    })
    # same title/date but different company -> distinct rows
    assert a != b


def test_urlless_dedup_handles_missing_title_and_date(conn, company_id):
    # NULL title/date must still collapse on re-insert (NULL-safe natural key)
    first = db.insert_signal(conn, {"company_id": company_id, "kind": "news"})
    second = db.insert_signal(conn, {"company_id": company_id, "kind": "news"})
    assert first == second
    assert len(db.get_signals(conn, company_id=company_id, kind="news")) == 1


def test_url_signal_dedup_unaffected(conn, company_id):
    # Existing (kind,url) dedup path must keep working.
    a = db.insert_signal(conn, {
        "company_id": company_id, "kind": "funding",
        "title": "Acme raises Series A", "url": "https://news.example/acme",
    })
    b = db.insert_signal(conn, {
        "company_id": company_id, "kind": "funding",
        "title": "Acme raises Series A (mirror)", "url": "https://news.example/acme",
    })
    assert a == b


# ---------------------------------------------------------------------------
# FIX 2 -- upsert_contact must not clobber known/verified data
# ---------------------------------------------------------------------------
def test_guessed_email_does_not_downgrade_verified(conn, company_id):
    cid = db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "email": "sara@acme.example", "email_status": "verified",
    })
    # A later pass guesses a different (weaker) address.
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "email": "s.alfulan@acme.example", "email_status": "guessed",
    })
    row = db.get_contacts(conn, company_id)[0]
    assert row["id"] == cid
    assert row["email"] == "sara@acme.example"
    assert row["email_status"] == "verified"


def test_better_status_upgrades_email(conn, company_id):
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "email": "guess@acme.example", "email_status": "guessed",
    })
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "email": "verified@acme.example", "email_status": "verified",
    })
    row = db.get_contacts(conn, company_id)[0]
    assert row["email"] == "verified@acme.example"
    assert row["email_status"] == "verified"


def test_email_set_when_existing_empty(conn, company_id):
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan", "title": "VP Engineering",
    })
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "email": "sara@acme.example", "email_status": "guessed",
    })
    row = db.get_contacts(conn, company_id)[0]
    assert row["email"] == "sara@acme.example"
    assert row["email_status"] == "guessed"


def test_invalid_never_overwrites_real_address(conn, company_id):
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "email": "sara@acme.example", "email_status": "unknown",
    })
    # "invalid" ranks below the default "unknown" -> must not clobber.
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "email": "sara@dead-domain.example", "email_status": "invalid",
    })
    row = db.get_contacts(conn, company_id)[0]
    assert row["email"] == "sara@acme.example"
    assert row["email_status"] == "unknown"


def test_linkedin_and_title_not_clobbered(conn, company_id):
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "title": "VP Engineering",
        "linkedin_url": "https://linkedin.com/in/sara",
    })
    # A later pass has no linkedin and a blank title; must not erase known data.
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan",
        "title": "", "linkedin_url": None, "phone": "+966500000000",
    })
    row = db.get_contacts(conn, company_id)[0]
    assert row["title"] == "VP Engineering"
    assert row["linkedin_url"] == "https://linkedin.com/in/sara"
    assert row["phone"] == "+966500000000"  # genuinely-new field still enriched


def test_enrich_fills_missing_title(conn, company_id):
    db.upsert_contact(conn, {"company_id": company_id, "name": "Sara Al Fulan"})
    db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Al Fulan", "title": "VP Engineering",
    })
    row = db.get_contacts(conn, company_id)[0]
    assert row["title"] == "VP Engineering"


# ---------------------------------------------------------------------------
# F13 -- double follow-up draft guard: a partial unique index on draft messages
# stops two concurrent followups sweeps (e.g. nightly cron + a web click) from
# both inserting the SAME (lead_id, step) draft. Sent/approved messages are not
# constrained (A/B variants + multi-touch history coexist).
# ---------------------------------------------------------------------------
def test_duplicate_draft_message_same_lead_step_is_rejected(conn, company_id):
    import sqlite3
    lead_id = db.upsert_lead(conn, {"company_id": company_id, "score": 70})
    db.insert_message(conn, {"lead_id": lead_id, "channel": "email", "step": 2,
                             "subject": "follow up", "body": "b", "status": "draft"})
    with pytest.raises(sqlite3.IntegrityError):
        db.insert_message(conn, {"lead_id": lead_id, "channel": "email", "step": 2,
                                 "subject": "dup", "body": "b", "status": "draft"})


def test_multiple_sent_messages_same_step_are_allowed(conn, company_id):
    # Sent history (and A/B fixtures) are NOT constrained by the draft-only index.
    lead_id = db.upsert_lead(conn, {"company_id": company_id, "score": 70})
    for i in range(3):
        db.insert_message(conn, {"lead_id": lead_id, "channel": "email", "step": 1,
                                 "subject": f"s{i}", "body": "b", "status": "sent"})
    sent = db.list_messages(conn, lead_id=lead_id, status="sent")
    assert len(sent) == 3


# ---------------------------------------------------------------------------
# F19 -- signal strength must be clamped to [0,1] at the storage choke points so
# a negative/overflowed strength can never produce a negative or >1 lead score.
# ---------------------------------------------------------------------------
def test_insert_signal_clamps_strength(conn, company_id):
    sid = db.insert_signal(conn, {"company_id": company_id, "kind": "funding",
                                  "title": "x", "strength": -2.0})
    assert db.get_signals(conn, company_id=company_id)[0]["strength"] == 0.0
    sid2 = db.insert_signal(conn, {"company_id": company_id, "kind": "hiring",
                                   "title": "y", "strength": 9.0})
    got = [s["strength"] for s in db.get_signals(conn, company_id=company_id)]
    assert max(got) == 1.0 and min(got) == 0.0


def test_update_signal_clamps_strength(conn, company_id):
    sid = db.insert_signal(conn, {"company_id": company_id, "kind": "funding",
                                  "title": "x", "strength": 0.5})
    db.update_signal(conn, sid, strength=-3.0)
    assert db.get_signals(conn, company_id=company_id)[0]["strength"] == 0.0


def test_signal_component_never_negative():
    from prospector import icp
    score, *_ = icp.signal_component([{"kind": "funding", "strength": -2.0,
                                       "signal_date": "2026-06-03"}])
    assert score >= 0.0
