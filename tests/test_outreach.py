"""Offline tests for signal-aware outreach generation.

No live network, no live LLM. We monkeypatch ``prospector.llm.json_complete`` (and
``prospector.llm.complete``) to return canned content, including one payload with an
em-dash to prove it gets stripped. DB tests run against an in-memory sqlite.
"""

from __future__ import annotations

import prospector.llm as llm
import prospector.outreach as outreach
from prospector import db
from prospector.outreach import (
    clean_text,
    draft_for_lead,
    generate_message,
    has_forbidden_dash,
    resolve_language,
    strip_dashes,
)


# --------------------------------------------------------------------------
# Fake LLM
# --------------------------------------------------------------------------
def _canned_email(prompt, *, system=None, **kw):
    # Deliberately contains an em-dash and a double-hyphen to prove stripping.
    return {
        "subject": "Riyadh expansion — quick idea",
        "body": (
            "Hi Sara, I saw Acme Robotics opened a new office in Riyadh -- "
            "congrats on the GCC push. the sender helps teams turn that kind of "
            "moment into pipeline. Would you have 15 minutes for a quick call?"
        ),
    }


def _canned_linkedin(prompt, *, system=None, **kw):
    return {
        "body": "Hi Sara — saw the Riyadh office news. Worth a quick chat? Best, Alex Morgan",
    }


def _boom(prompt, *, system=None, **kw):
    raise RuntimeError("network down")


def _patch_llm(monkeypatch, fn):
    monkeypatch.setattr(llm, "json_complete", fn)
    # complete() must never be hit in these tests; make it explode if it is.
    monkeypatch.setattr(llm, "complete", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("complete() should not be called by outreach")))


def _lead(**over):
    base = {
        "id": 1,
        "company_name": "Acme Robotics",
        "domain": "acme.example",
        "industry": "proptech",
        "contact_name": "Sara Khan",
        "contact_title": "VP Operations",
        "contact_email": "sara@acme.example",
        "contact_language": "en",
        "signal_kind": "expansion",
        "signal_title": "Acme Robotics opens new office in Riyadh",
        "signal_summary": "Acme Robotics opens new office in Riyadh to serve GCC clients.",
        "signal_url": "https://news.example.com/acme-riyadh",
        "top_signal_id": 7,
        "score": 88.0,
        "reason": "top signal: expansion",
    }
    base.update(over)
    return base


# --------------------------------------------------------------------------
# Pure text hygiene
# --------------------------------------------------------------------------
def test_strip_dashes_em_and_en():
    assert strip_dashes("Acme — fast") == "Acme, fast"
    assert strip_dashes("2024–2026") == "2024, 2026"
    assert strip_dashes("scope -- here") == "scope, here"


def test_strip_dashes_keeps_plain_hyphen():
    assert strip_dashes("co-founder 15-min") == "co-founder 15-min"


def test_clean_text_removes_markdown_and_dashes():
    out = clean_text("**Bold** title — done\n\n\n\nnext")
    assert "**" not in out
    assert not has_forbidden_dash(out)


def test_has_forbidden_dash():
    assert has_forbidden_dash("a — b") is True
    assert has_forbidden_dash("a -- b") is True
    assert has_forbidden_dash("a - b") is False


# --------------------------------------------------------------------------
# Language resolution
# --------------------------------------------------------------------------
def test_resolve_language_explicit_wins():
    assert resolve_language(_lead(contact_language="fr"), "ar", None) == "ar"


def test_resolve_language_contact_fallback():
    assert resolve_language(_lead(contact_language="fr"), None, None) == "fr"


def test_resolve_language_default_en():
    lead = _lead(contact_language=None)
    assert resolve_language(lead, None, None) == "en"


def test_resolve_language_unsupported_falls_back():
    assert resolve_language(_lead(contact_language="de"), None, None) == "en"


# --------------------------------------------------------------------------
# generate_message
# --------------------------------------------------------------------------
def test_generate_email_strips_dashes(monkeypatch):
    _patch_llm(monkeypatch, _canned_email)
    msg = generate_message(_lead(), channel="email")
    assert msg["language"] == "en"
    assert msg["subject"]
    assert msg["body"]
    # The canned content had an em-dash AND a double hyphen: both gone.
    assert not has_forbidden_dash(msg["subject"])
    assert not has_forbidden_dash(msg["body"])
    assert "—" not in (msg["subject"] + msg["body"])
    assert "–" not in (msg["subject"] + msg["body"])


def test_generate_email_opens_with_signal(monkeypatch):
    _patch_llm(monkeypatch, _canned_email)
    msg = generate_message(_lead(), channel="email")
    # the signal (Riyadh) surfaces in the body
    assert "Riyadh" in msg["body"]


def test_generate_linkedin_has_no_subject(monkeypatch):
    _patch_llm(monkeypatch, _canned_linkedin)
    msg = generate_message(_lead(), channel="linkedin")
    assert msg["subject"] is None
    assert msg["body"]
    assert not has_forbidden_dash(msg["body"])


def test_generate_honors_language(monkeypatch):
    _patch_llm(monkeypatch, _canned_email)
    msg = generate_message(_lead(contact_language="fr"), channel="email")
    assert msg["language"] == "fr"


def test_generate_fallback_when_llm_fails(monkeypatch):
    _patch_llm(monkeypatch, _boom)
    msg = generate_message(_lead(), channel="email")
    # deterministic fallback still produces a clean, dash-free message
    assert msg["body"]
    assert msg["subject"]
    assert not has_forbidden_dash(msg["body"])
    assert not has_forbidden_dash(msg["subject"])
    # fallback honors the signal language too
    assert msg["language"] == "en"


def test_generate_fallback_french_clean(monkeypatch):
    _patch_llm(monkeypatch, _boom)
    msg = generate_message(_lead(contact_language="fr"), channel="email")
    assert msg["language"] == "fr"
    assert not has_forbidden_dash(msg["body"])


def test_generate_missing_body_uses_fallback(monkeypatch):
    _patch_llm(monkeypatch, lambda p, *, system=None, **k: {"subject": "x"})  # no body
    msg = generate_message(_lead(), channel="email")
    assert msg["body"]  # fallback body filled in


# --------------------------------------------------------------------------
# No-signal leads (people-first / known-company) -> profile-led, never invent a signal
# --------------------------------------------------------------------------
def _no_signal_lead(**over):
    return _lead(signal_kind="", signal_title="", signal_summary="",
                 signal_url="", top_signal_id=None,
                 reason="people-first match. title match: VP Operations", **over)


def test_build_user_prompt_omits_detected_signal_when_none():
    # With a signal: the prompt states it. Without: it must NOT claim a detected
    # signal (which would invite the LLM to fabricate one) and should give the
    # honest role-based reason instead.
    with_sig = outreach.build_user_prompt(_lead(), channel="email")
    assert "Detected buying signal" in with_sig

    no_sig = outreach.build_user_prompt(_no_signal_lead(), channel="email")
    assert "Detected buying signal" not in no_sig
    assert "recent activity at the company" not in no_sig
    # role of the recipient is carried so the model can open on fit
    assert "VP Operations" in no_sig


def test_build_system_prompt_no_signal_forbids_inventing_a_signal():
    sys_sig = outreach.build_system_prompt(channel="email", language="en", has_signal=True)
    assert "buying signal" in sys_sig.lower()

    sys_no = outreach.build_system_prompt(channel="email", language="en", has_signal=False)
    low = sys_no.lower()
    # must tell the model not to fabricate a signal, and to open on role/fit
    assert "no buying signal" in low or "no signal" in low or "not invent" in low
    assert "role" in low or "fit" in low


def test_no_signal_fallback_is_profile_led_not_fake_activity():
    msg = outreach._fallback_message(_no_signal_lead(), channel="email", language="en")
    body = msg["body"].lower()
    assert "recent activity" not in body          # no phantom signal
    assert "acme robotics" in body                # company referenced
    # opens on the person's role, not a made-up moment
    assert "vp operations" in body or "operations" in body


# --------------------------------------------------------------------------
# F11: the offline fallback must not leak a raw GNews source suffix or a
# near-duplicate of the summary into client-facing copy.
# --------------------------------------------------------------------------
def test_signal_line_strips_gnews_suffix_and_dedups_near_duplicate():
    lead = _lead(
        signal_title="Colliers Kansas City strengthens REMS platform with strategic new hire - Colliers",
        signal_summary="Colliers Kansas City strengthened its REMS platform with a strategic new hire.",
        signal_kind="job_change",
    )
    line = outreach._signal_line(lead)
    assert " - Colliers" not in line                       # source suffix gone
    # The near-duplicate title+summary collapses to one clean sentence (the
    # summary), not two almost-identical clauses.
    assert line.lower().count("rems platform") == 1
    assert "(signal type: job_change)" in line


def test_fallback_body_has_no_gnews_suffix(monkeypatch):
    _patch_llm(monkeypatch, _boom)
    lead = _lead(
        signal_title="Acme expands to Riyadh - Disrupt Africa",
        signal_summary="Acme expanded its footprint to Riyadh.",
    )
    body = generate_message(lead, channel="email")["body"]
    assert "Disrupt Africa" not in body


# --------------------------------------------------------------------------
# F22: the EN no-signal fallback must not leave a dangling 'turn that into'
# pronoun with no antecedent.
# --------------------------------------------------------------------------
def test_no_signal_en_fallback_has_no_dangling_pronoun():
    body = outreach._fallback_message(_no_signal_lead(), channel="email",
                                      language="en")["body"]
    assert "turn that into" not in body.lower()    # 'that' has no antecedent here
    assert "concrete results" in body.lower()      # value still stated
    # The signal-led path KEEPS the antecedent-bearing phrasing.
    sig_body = outreach._fallback_message(_lead(), channel="email", language="en")["body"]
    assert "turn that into concrete results" in sig_body.lower()


# --------------------------------------------------------------------------
# draft_for_lead persistence (in-memory db)
# --------------------------------------------------------------------------
def _seed_lead(conn) -> int:
    company_id = db.upsert_company(conn, {
        "name": "Acme Robotics", "domain": "acme.example",
        "industry": "proptech", "hq_geo": "Riyadh",
    })
    contact_id = db.upsert_contact(conn, {
        "company_id": company_id, "name": "Sara Khan",
        "title": "VP Operations", "email": "sara@acme.example", "language": "en",
    })
    signal_id = db.insert_signal(conn, {
        "company_id": company_id, "contact_id": contact_id, "kind": "expansion",
        "title": "Acme Robotics opens new office in Riyadh",
        "summary": "Acme Robotics opens new office in Riyadh to serve GCC clients.",
        "url": "https://news.example.com/acme-riyadh", "source": "searxng:news",
        "signal_date": "2026-05-20", "strength": 0.8,
    })
    lead_id = db.upsert_lead(conn, {
        "company_id": company_id, "contact_id": contact_id, "icp_id": None,
        "score": 88.0, "icp_match": 0.7, "signal_score": 0.8, "recency_score": 1.0,
        "top_signal_id": signal_id, "reason": "top signal: expansion",
    })
    return lead_id, signal_id


def test_draft_for_lead_persists_draft(monkeypatch):
    _patch_llm(monkeypatch, _canned_email)
    conn = db.init_db(":memory:")
    lead_id, signal_id = _seed_lead(conn)

    message_id = draft_for_lead(conn, lead_id, channel="email")
    assert isinstance(message_id, int)

    rows = db.list_messages(conn, lead_id=lead_id)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "draft"
    assert row["channel"] == "email"
    assert row["lead_id"] == lead_id
    assert row["signal_id"] == signal_id  # tied to the top signal
    assert row["subject"]
    assert row["body"]
    assert row["language"] == "en"
    # persisted text is clean
    assert not has_forbidden_dash(row["subject"])
    assert not has_forbidden_dash(row["body"])
    conn.close()


def test_draft_for_lead_linkedin_no_subject(monkeypatch):
    _patch_llm(monkeypatch, _canned_linkedin)
    conn = db.init_db(":memory:")
    lead_id, _ = _seed_lead(conn)

    message_id = draft_for_lead(conn, lead_id, channel="linkedin")
    row = db.list_messages(conn, lead_id=lead_id)[0]
    assert row["channel"] == "linkedin"
    assert row["subject"] is None
    assert row["body"]
    conn.close()


def test_draft_for_lead_unknown_lead_raises(monkeypatch):
    _patch_llm(monkeypatch, _canned_email)
    conn = db.init_db(":memory:")
    try:
        draft_for_lead(conn, 999)
        assert False, "expected ValueError"
    except ValueError:
        pass
    finally:
        conn.close()


def test_draft_for_lead_with_campaign_and_variant(monkeypatch):
    _patch_llm(monkeypatch, _canned_email)
    conn = db.init_db(":memory:")
    lead_id, _ = _seed_lead(conn)
    campaign_id = db.upsert_campaign(conn, "ksa-expansion", channel="email")

    mid = draft_for_lead(conn, lead_id, campaign_id=campaign_id, variant="A", step=2)
    row = db.list_messages(conn, lead_id=lead_id)[0]
    assert row["campaign_id"] == campaign_id
    assert row["variant"] == "A"
    assert row["step"] == 2
    conn.close()
