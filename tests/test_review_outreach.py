"""Regression tests for the confirmed outreach-group review findings.

These cover FIVE fixes, all behavior-preserving hardening:

  FIX 1  build_system_prompt consumes the EXACT keys campaign.optimize writes
         (tone_hint / winning_signal_kinds / winning_subjects) so the learning
         loop actually reaches the prompt.
  FIX 2  reply hygiene reuses outreach.strip_dashes/clean_text -> a single
         implementation that strips U+2012 / U+2015 / U+2212 (and markdown).
  FIX 3  draft_for_lead is idempotent: a second call yields the SAME draft, not
         a duplicate row.
  FIX 4  campaign.optimize never returns best_variant == "n/a".
  FIX 5  ingest_reply loads the lead directly by id (display join), so even a
         low-scored lead is drafted with personalization context.

Fully offline: llm.json_complete / llm.complete are monkeypatched.
"""

from __future__ import annotations

import prospector.campaign as campaign
import prospector.llm as llm
import prospector.outreach as outreach
import prospector.reply as reply_mod
from prospector import db


# --------------------------------------------------------------------------
# FIX 1 — producer/consumer key alignment
# --------------------------------------------------------------------------
def test_build_system_prompt_consumes_optimize_keys():
    # The dict shape here is EXACTLY what campaign.optimize persists.
    learnings = {
        "winning_signal_kinds": ["funding_round", "leadership_change"],
        "best_variant": "A",
        "winning_subjects": ["Quick idea for Acme", "Riyadh expansion"],
        "reply_rate": 0.42,
        "tone_hint": "Lead with the signal type that has converted before; keep it short and specific.",
    }
    prompt = outreach.build_system_prompt(channel="email", language="en", learnings=learnings)
    # tone_hint folded in
    assert "Lead with the signal type that has converted before" in prompt
    # winning_subjects folded in (underscore-free, both present)
    assert "Quick idea for Acme" in prompt
    assert "Riyadh expansion" in prompt
    # winning_signal_kinds folded in (rendered human, underscores -> spaces)
    assert "funding round" in prompt
    assert "leadership change" in prompt


def test_optimize_value_keys_match_consumer():
    # Producer (campaign.optimize) and consumer (outreach) must agree on keys.
    conn = db.init_db(":memory:")
    _seed_replied_messages(conn, variant="A")
    summary = campaign.optimize(conn, min_sample=1)
    assert summary["persisted"] is True
    rec = db.get_learning(conn, "best_outreach")
    value = rec["value"]
    # exact keys the consumer reads
    for k in ("tone_hint", "winning_signal_kinds", "winning_subjects"):
        assert k in value, f"optimize must write {k!r}"
    prompt = outreach.build_system_prompt(channel="email", language="en", learnings=value)
    if value["tone_hint"]:
        assert value["tone_hint"] in prompt
    conn.close()


def test_build_system_prompt_no_learnings_is_stable():
    base = outreach.build_system_prompt(channel="email", language="en")
    assert "SDR" in base
    assert not outreach.has_forbidden_dash(base)


# --------------------------------------------------------------------------
# FIX 2 — reply reuses the ONE shared hygiene implementation
# --------------------------------------------------------------------------
def test_reply_strip_dashes_is_outreach_implementation():
    # Same callable object -> a single source of truth.
    assert reply_mod.strip_dashes("a — b") == outreach.strip_dashes("a — b")
    assert reply_mod.clean_text("**x** — y") == outreach.clean_text("**x** — y")


def test_reply_strip_dashes_covers_figure_horizontal_minus():
    # figure-dash U+2012, horizontal-bar U+2015, minus U+2212
    for ch in ("‒", "―", "−"):
        out = reply_mod.strip_dashes(f"left {ch} right")
        assert ch not in out
        assert "left" in out and "right" in out


def test_draft_reply_strips_exotic_dashes(monkeypatch):
    # The model returns text laced with U+2012 / U+2015 / U+2212; draft is clean.
    monkeypatch.setattr(
        llm, "complete",
        lambda *a, **k: "Range 10‒20, bar―break, minus−sign here.",
    )
    out = reply_mod.draft_reply("Yes please", sentiment="positive")
    assert "‒" not in out
    assert "―" not in out
    assert "−" not in out
    assert out.strip()


def test_fallback_draft_is_dash_clean():
    out = reply_mod._fallback_draft("unsubscribe", "en")
    for ch in ("‒", "–", "—", "―", "−"):
        assert ch not in out
    assert "removed" in out.lower()


# --------------------------------------------------------------------------
# FIX 3 — draft_for_lead idempotency
# --------------------------------------------------------------------------
def _canned_email(prompt, *, system=None, **kw):
    return {"subject": "Quick idea", "body": "Hi Sara, saw the Riyadh news. 15 minutes?"}


def _seed_lead(conn):
    company_id = db.upsert_company(conn, {
        "name": "Acme Robotics", "domain": "acme.example", "industry": "proptech",
    })
    contact_id = db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Khan",
        "title": "VP Operations", "email": "sara@acme.example", "language": "en",
    })
    signal_id = db.insert_signal(conn, {
        "company_id": company_id, "contact_id": contact_id, "kind": "expansion",
        "title": "Acme opens Riyadh office", "summary": "Acme opens Riyadh office.",
        "url": "https://news.example.com/acme", "source": "searxng:news",
        "signal_date": "2026-05-20", "strength": 0.8,
    })
    lead_id = db.upsert_lead(conn, {
        "company_id": company_id, "contact_id": contact_id, "icp_id": None,
        "score": 88.0, "top_signal_id": signal_id, "reason": "top signal: expansion",
    })
    return lead_id, signal_id


def test_draft_for_lead_is_idempotent(monkeypatch):
    monkeypatch.setattr(llm, "json_complete", _canned_email)
    monkeypatch.setattr(llm, "complete", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("complete() should not be called")))
    conn = db.init_db(":memory:")
    lead_id, _ = _seed_lead(conn)

    first = outreach.draft_for_lead(conn, lead_id, channel="email")
    second = outreach.draft_for_lead(conn, lead_id, channel="email")

    assert first == second  # same draft id returned, no duplicate
    rows = db.list_messages(conn, lead_id=lead_id, status="draft")
    assert len(rows) == 1
    conn.close()


def test_draft_for_lead_idempotent_per_channel(monkeypatch):
    # Different channels are independent drafts (idempotency is per channel).
    def fake(prompt, *, system=None, **kw):
        # linkedin path expects no subject; email expects subject -> both fine.
        return {"subject": "Quick idea", "body": "Hi Sara, Riyadh news. Chat?"}
    monkeypatch.setattr(llm, "json_complete", fake)
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "x")
    conn = db.init_db(":memory:")
    lead_id, _ = _seed_lead(conn)

    e1 = outreach.draft_for_lead(conn, lead_id, channel="email")
    l1 = outreach.draft_for_lead(conn, lead_id, channel="linkedin")
    e2 = outreach.draft_for_lead(conn, lead_id, channel="email")

    assert e1 == e2
    assert l1 != e1
    assert len(db.list_messages(conn, lead_id=lead_id, status="draft")) == 2
    conn.close()


# --------------------------------------------------------------------------
# FIX 4 — optimize never picks "n/a" as best_variant
# --------------------------------------------------------------------------
def _seed_replied_messages(conn, *, variant=None):
    """Seed sent+replied messages so optimize has evidence. variant=None means
    the message has no variant -> it lands in the "n/a" bucket."""
    company_id = db.upsert_company(conn, {"name": "Acme", "domain": "a.example"})
    contact_id = db.upsert_contact(conn, {"company_id": company_id, "name": "S", "language": "en"})
    signal_id = db.insert_signal(conn, {
        "company_id": company_id, "contact_id": contact_id, "kind": "funding_round",
        "title": "Acme raises Series B", "summary": "Acme raises Series B.",
        "url": "https://x.example/acme", "source": "searxng:news",
        "signal_date": "2026-05-20", "strength": 0.9,
    })
    lead_id = db.upsert_lead(conn, {
        "company_id": company_id, "contact_id": contact_id, "icp_id": None,
        "score": 90.0, "top_signal_id": signal_id, "reason": "x",
    })
    for i in range(3):
        mid = db.insert_message(conn, {
            "lead_id": lead_id, "signal_id": signal_id, "channel": "email",
            "subject": f"Series B idea {i}", "body": "b", "language": "en",
            "status": "sent", "variant": variant,
        })
        db.update_message(conn, mid, replied=1, reply_sentiment="positive")
    return lead_id


def test_optimize_never_returns_na_variant():
    # All messages have NO variant -> they all fall into the "n/a" bucket, which
    # is the only bucket with replies. best_variant must NOT be "n/a".
    conn = db.init_db(":memory:")
    _seed_replied_messages(conn, variant=None)
    summary = campaign.optimize(conn, min_sample=1)
    assert summary["best_variant"] != "n/a"
    assert summary["best_variant"] is None  # nothing real to recommend
    rec = db.get_learning(conn, "best_outreach")
    assert rec["value"]["best_variant"] != "n/a"
    conn.close()


def test_optimize_picks_real_variant_over_na():
    conn = db.init_db(":memory:")
    _seed_replied_messages(conn, variant="A")
    summary = campaign.optimize(conn, min_sample=1)
    assert summary["best_variant"] == "A"


def test_optimize_ignores_followup_angle_as_best_variant():
    """A follow-up angle (stored in the variant column for step>1 messages) must
    never be recommended as the first-touch best_variant: feeding it into a cold
    first email fabricates a non-existent 'earlier note'. Follow-ups go only to
    already-engaged leads and reply at a higher rate, so an unfiltered winner
    would pick the follow-up angle."""
    conn = db.init_db(":memory:")
    company_id = db.upsert_company(conn, {"name": "Acme", "domain": "a.example"})
    contact_id = db.upsert_contact(conn, {"company_id": company_id, "name": "S", "language": "en"})
    lead_id = db.upsert_lead(conn, {"company_id": company_id, "contact_id": contact_id,
                                    "icp_id": None, "score": 90.0, "reason": "x"})
    for i in range(3):  # first-touch A, no replies
        db.insert_message(conn, {"lead_id": lead_id, "channel": "email", "step": 1,
                                 "subject": f"a{i}", "body": "b", "variant": "A", "status": "sent"})
    for i in range(3):  # follow-up angle, all replied
        m = db.insert_message(conn, {"lead_id": lead_id, "channel": "email", "step": 2,
                                     "subject": f"f{i}", "body": "b",
                                     "variant": "follow_up_value", "status": "sent"})
        db.update_message(conn, m, replied=1, reply_sentiment="positive")
    summary = campaign.optimize(conn, min_sample=1)
    assert summary["best_variant"] in (None, "A", "B"), summary["best_variant"]
    conn.close()


def test_choose_variant_ignores_non_ab_learned_variant():
    """outreach._choose_variant must not apply a non-A/B learned variant (a
    sequence angle) to a step-1 first touch, while still exploiting a real A/B."""
    from prospector import outreach
    assert outreach._choose_variant(10, {"best_variant": "follow_up_value"}) in ("A", "B")
    assert outreach._choose_variant(10, {"best_variant": "A"}) == "A"


# --------------------------------------------------------------------------
# FIX 5 — ingest_reply loads the lead by id (personalization for low-scored leads)
# --------------------------------------------------------------------------
def test_ingest_reply_personalizes_low_scored_lead(monkeypatch):
    conn = db.init_db(":memory:")
    company_id = db.upsert_company(conn, {
        "name": "Globex KSA", "domain": "globex.example", "industry": "proptech",
    })
    contact_id = db.upsert_contact(conn, {
        "company_id": company_id, "name": "Omar Farouk",
        "title": "COO", "language": "en",
    })
    signal_id = db.insert_signal(conn, {
        "company_id": company_id, "contact_id": contact_id, "kind": "expansion",
        "title": "Globex opens Jeddah branch", "summary": "Globex opens Jeddah branch.",
        "url": "https://x.example/globex", "source": "searxng:news",
        "signal_date": "2026-05-20", "strength": 0.5,
    })
    # Deliberately LOW score: a top-1000 score-ranked list could still include it,
    # but get_lead alone would miss the join fields. The by-id join must supply them.
    lead_id = db.upsert_lead(conn, {
        "company_id": company_id, "contact_id": contact_id, "icp_id": None,
        "score": 3.0, "top_signal_id": signal_id, "reason": "low",
    })
    msg_id = db.insert_message(conn, {
        "lead_id": lead_id, "subject": "Hi", "body": "Saw Jeddah news.",
        "language": "en", "status": "sent",
    })

    captured = {}

    def fake_complete(prompt, *, system=None, **k):
        captured["prompt"] = prompt
        return "Glad to hear from you. 15 minutes this week?"

    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {"sentiment": "positive"})
    monkeypatch.setattr(llm, "complete", fake_complete)

    reply_id = reply_mod.ingest_reply(conn, message_id=msg_id, lead_id=lead_id,
                                      text="Yes, tell me more.")
    assert isinstance(reply_id, int)
    # The drafting prompt got the personalization context from the by-id join.
    prompt = captured["prompt"]
    assert "Omar Farouk" in prompt          # contact_name from the join
    assert "Globex KSA" in prompt           # company_name from the join
    assert "Jeddah" in prompt               # signal_title from the join
    conn.close()
