"""Signal-aware AI outreach generation.

The personalized message is the payoff of the whole pipeline: it OPENS with the
buying signal we detected (so the prospect immediately sees relevance), ties that
signal to a value prop, and closes with a soft, low-friction CTA (a quick 15-min
call). This is the core promise: *right buyer, right time, right message.*

Design rules baked in:
  * FREE-FIRST + DeepSeek only: generation goes through ``prospector.llm`` (DeepSeek).
    There is a deterministic offline fallback so the module never hard-crashes and
    tests run without network.
  * NEVER fabricate: we only feed the model facts already in the lead row. Unknown
    fields stay blank; we never invent company names, dates, or numbers.
  * NO em-dash / en-dash in client-facing text. The model output is post-processed
    to strip "--" / em / en dashes (the house-style rule).
  * Languages: en / ar / fr supported; defaults to the contact's language, then the
    ICP's first language, then "en".
  * channel "email"  -> {subject, body}
    channel "linkedin" -> {subject: None, body} (shorter, connection-note tone).
"""

from __future__ import annotations

import difflib
import logging
import re

from . import config, db, llm

log = logging.getLogger("prospector.outreach")

SUPPORTED_LANGUAGES = ("en", "ar", "fr")
DEFAULT_LANGUAGE = "en"


class SuppressedError(Exception):
    """Raised when the lead's contact is on the do-not-contact list."""

# Word budgets per channel (lower, upper). The system prompt asks the model to
# respect these; the fallback honors them too.
WORD_BUDGET = {
    "email": (60, 110),
    "linkedin": (40, 70),
}

# Characters we never allow in client-facing output (em-dash, en-dash, plus a few
# look-alikes: figure dash, horizontal bar, minus sign).
_DASH_CHARS = "—–‒―−"
# Absorb any whitespace flanking a real em/en dash so "Acme — fast" -> "Acme, fast".
_DASH_RE = re.compile(f"\\s*[{_DASH_CHARS}]\\s*")
# A double hyphen is the ASCII way people fake an em-dash; collapse it too.
_DOUBLE_HYPHEN_RE = re.compile(r"\s*--+\s*")
# Detection variants (no whitespace absorption) for has_forbidden_dash.
_DASH_ANY_RE = re.compile(f"[{_DASH_CHARS}]")
# Light markdown the model might add despite instructions.
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_MD_FENCE_RE = re.compile(r"```[a-zA-Z]*")


# --------------------------------------------------------------------------
# Text hygiene
# --------------------------------------------------------------------------
def strip_dashes(text: str | None) -> str:
    """Replace every em/en-style dash with a comma+space, then tidy spacing.

    "Acme — fast growth" -> "Acme, fast growth". Plain hyphens in compound words
    (co-founder, 15-min) are preserved.
    """
    if not text:
        return ""
    # Double hyphen -> ", " (people fake em-dashes this way).
    text = _DOUBLE_HYPHEN_RE.sub(", ", text)
    # Real em/en dashes -> ", " too.
    text = _DASH_RE.sub(", ", text)
    return text


def strip_markdown(text: str | None) -> str:
    """Remove the light markdown a model may emit (bold/italic/heading/fences)."""
    if not text:
        return ""
    text = _MD_FENCE_RE.sub("", text)
    text = _MD_HEADING_RE.sub("", text)
    text = _MD_BOLD_RE.sub(r"\1", text)
    text = _MD_ITALIC_RE.sub(r"\1", text)
    return text


def _collapse_ws(text: str) -> str:
    # Collapse runs of spaces/tabs but KEEP line breaks (email bodies have paragraphs).
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in (text or "").splitlines()]
    # Drop leading/trailing blank lines; collapse 3+ blank lines to a single one.
    out: list[str] = []
    blanks = 0
    for ln in lines:
        if ln:
            blanks = 0
            out.append(ln)
        else:
            blanks += 1
            if blanks == 1 and out:
                out.append("")
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out).strip()


def clean_text(text: str | None) -> str:
    """Full client-facing sanitization: markdown out, dashes out, whitespace tidy."""
    return _collapse_ws(strip_dashes(strip_markdown(text)))


def has_forbidden_dash(text: str | None) -> bool:
    """True if any em/en-style dash (or faked double hyphen) remains."""
    if not text:
        return False
    return bool(_DASH_ANY_RE.search(text) or _DOUBLE_HYPHEN_RE.search(text))


# --------------------------------------------------------------------------
# Language resolution
# --------------------------------------------------------------------------
def resolve_language(lead: dict, language: str | None, learnings: dict | None = None) -> str:
    """Pick the output language: explicit arg > contact language > ICP first > en."""
    candidates = [
        language,
        lead.get("contact_language"),
    ]
    # An ICP config may ride along inside learnings or the lead for context.
    icp_langs = None
    if learnings and isinstance(learnings.get("languages"), (list, tuple)):
        icp_langs = learnings.get("languages")
    elif isinstance(lead.get("icp_languages"), (list, tuple)):
        icp_langs = lead.get("icp_languages")
    if icp_langs:
        candidates.append(icp_langs[0] if icp_langs else None)
    for c in candidates:
        if c:
            c = str(c).strip().lower()[:2]
            if c in SUPPORTED_LANGUAGES:
                return c
    return DEFAULT_LANGUAGE


_LANG_NAME = {"en": "English", "ar": "Arabic", "fr": "French"}


# --------------------------------------------------------------------------
# Prompt building
# --------------------------------------------------------------------------
def _has_signal(lead: dict) -> bool:
    """True iff a real buying signal was detected for this lead.

    People-first and known-company leads carry NO signal (signal_score 0); the
    drafter must open on role/fit for them, never on a fabricated 'signal'."""
    return bool((lead.get("signal_title") or lead.get("signal_summary")
                 or lead.get("signal_kind") or "").strip())


def _reason_line(lead: dict) -> str:
    """Honest, signal-free reason to reach out: the recipient's role + company fit."""
    title = (lead.get("contact_title") or "").strip()
    company = (lead.get("company_name") or "the company").strip()
    industry = (lead.get("industry") or "").strip()
    if title:
        base = f"their role as {title} at {company}"
    else:
        base = f"their work at {company}"
    return f"{base} in {industry}" if industry else base


def _signal_line(lead: dict) -> str:
    """One CLEAN human sentence describing the detected signal (facts only).

    Strips a trailing Google-News source-attribution suffix (' - Colliers') from
    the title and drops the title when it is a near-duplicate of the summary, so
    the offline fallback never leaks a source tag or two almost-identical
    sentences into client-facing copy.
    """
    title = (lead.get("signal_title") or "").strip()
    summary = (lead.get("signal_summary") or "").strip()
    kind = (lead.get("signal_kind") or "").strip()

    # Strip a trailing ' - <source>' GNews suffix from the title, but only when
    # other text remains, so a legitimately hyphenated standalone title survives.
    if title and (summary or " - " in title):
        stripped = re.sub(r"\s+-\s+[^-]+$", "", title).strip()
        if stripped:
            title = stripped

    # Prefer the summary; include the title only when it is NOT a near-duplicate
    # (exact-only dedup let two almost-identical sentences both through).
    bits: list[str] = []
    if summary:
        if title and difflib.SequenceMatcher(None, title.lower(), summary.lower()).ratio() <= 0.7:
            bits.append(title)
        bits.append(summary)
    elif title:
        bits.append(title)
    detail = ". ".join(dict.fromkeys(bits))

    if detail and kind:
        return f"{detail} (signal type: {kind})"
    if detail:
        return detail
    if kind:
        return f"a recent {kind.replace('_', ' ')} signal"
    return "recent activity at the company"


_ANGLE_HINT = {
    # A/B framings for the first touch (A = default signal-led, so no hint).
    "B": "Open with the concrete outcome or value you can create for them, then "
         "connect it to the detected signal (lead with the value, not the signal).",
    # Sequence step framings.
    "follow_up_value": "This is a brief follow-up to an earlier note that went "
                       "unanswered. Do not guilt-trip; add one new, concrete reason "
                       "to talk and keep it shorter than a first email.",
    "soft_breakup": "This is a final, low-pressure follow-up. Acknowledge they are "
                    "busy, make it easy to say no, and leave the door open.",
}


def _variant_for(lead_id: int) -> str:
    """Balanced A/B assignment for the first touch (parity on the lead id), so
    campaign.optimize() can actually learn which framing converts."""
    return "A" if (lead_id % 2 == 0) else "B"


def _choose_variant(lead_id: int, learnings: dict | None) -> str:
    """Exploit the learned best_variant most of the time (3 in 4), explore the
    balanced A/B split otherwise, so optimize()'s winner actually gets used while
    a control arm keeps measuring. Closes the A/B learning loop."""
    best = (learnings or {}).get("best_variant")
    # Only exploit a FIRST-TOUCH A/B winner. Sequence steps store their angle
    # name (follow_up_value / soft_breakup) in the same variant column, and a
    # follow-up angle must never be applied to a step-1 cold email (it would
    # claim a non-existent 'earlier note'). Anything not in {A,B} falls through.
    if best in ("A", "B") and lead_id % 4 != 0:
        return best
    return _variant_for(lead_id)


def build_system_prompt(*, channel: str, language: str, learnings: dict | None = None,
                        step: int = 1, angle: str | None = None,
                        has_signal: bool = True) -> str:
    lo, hi = WORD_BUDGET.get(channel, WORD_BUDGET["email"])
    lang_name = _LANG_NAME.get(language, "English")
    sender = config.SENDER_NAME
    if channel == "linkedin":
        shape = (
            "Write a LinkedIn connection note. No subject line. Keep it to "
            f"{lo} to {hi} words. Warm, peer to peer, not salesy."
        )
    else:
        shape = (
            "Write a cold outreach EMAIL. Provide a short, specific subject line "
            f"(under 8 words) and a body of {lo} to {hi} words."
        )
    if has_signal:
        structure = (
            "Structure: (1) OPEN by referencing the specific buying signal we detected, "
            "so the reader instantly sees why you reached out now. "
            f"(2) Tie that signal to one concrete, relevant way {sender} can help. "
        )
    else:
        # No buying signal was detected (this is a profile/role-targeted prospect).
        # The model MUST NOT invent or imply a signal/news/event.
        structure = (
            "IMPORTANT: no buying signal was detected for this prospect, so do NOT "
            "invent or imply any news, event, funding, hiring or 'recent activity'. "
            "Structure: (1) OPEN by referencing their ROLE and why their team is a "
            f"natural fit for what {sender} does (you reached out because of their role, "
            f"not a specific event). (2) Give one concrete, relevant way {sender} can help. "
        )
    rules = (
        f"You are an SDR writing on behalf of {sender}, a B2B consultant. "
        f"Write entirely in {lang_name}. "
        f"{shape} "
        f"{structure}"
        "(3) Close with a soft, low friction call to action: ask for a quick 15 minute call. "
        "Be human and specific. No flattery, no buzzwords, no fabricated facts or numbers. "
        "Only use facts you are given. If a detail is unknown, do not invent it. "
        "CRITICAL: never use an em dash or en dash anywhere. Use a comma, the word 'to' for "
        "ranges, or a period. Do not use markdown formatting."
    )
    if learnings:
        # Consume the EXACT keys campaign.optimize writes into the "best_outreach"
        # learning so the loop actually closes: tone_hint, winning_signal_kinds,
        # winning_subjects. (Legacy aliases kept for forward/backward compat.)
        tone = learnings.get("tone_hint") or learnings.get("winning_angle") or learnings.get("angle")
        kinds = learnings.get("winning_signal_kinds")
        subjects = learnings.get("winning_subjects")
        # Single-string legacy subject aliases still honored.
        if not subjects:
            legacy_subj = learnings.get("subject_pattern") or learnings.get("winning_subject")
            if legacy_subj:
                subjects = [legacy_subj]

        extra = []
        if tone:
            extra.append(f"What has converted before: {tone}")
        if kinds and isinstance(kinds, (list, tuple)):
            kind_str = ", ".join(str(k).replace("_", " ") for k in kinds if k)
            if kind_str:
                extra.append(
                    "Signal types that convert best (lead with these when relevant): "
                    f"{kind_str}."
                )
        if subjects and isinstance(subjects, (list, tuple)):
            subj_str = "; ".join(str(s) for s in subjects if s)
            if subj_str:
                extra.append(f"Subject lines like these perform well: {subj_str}.")
        elif subjects:
            extra.append(f"Subject lines like this perform well: {subjects}.")
        if extra:
            rules += " " + " ".join(extra)
    if step > 1:
        rules += (f" This is message number {step} in a polite follow-up sequence; "
                  "earlier messages went unanswered.")
    # Apply the angle framing (A/B at step 1, or the sequence angle at step 2+).
    hint = _ANGLE_HINT.get(angle or "")
    if hint:
        rules += " " + hint
    return rules


def build_user_prompt(lead: dict, *, channel: str) -> str:
    company = (lead.get("company_name") or "the company").strip()
    contact = (lead.get("contact_name") or "").strip()
    title = (lead.get("contact_title") or "").strip()
    industry = (lead.get("industry") or "").strip()

    lines = [f"Company: {company}"]
    if contact:
        who = contact + (f", {title}" if title else "")
        lines.append(f"Recipient: {who}")
    if industry:
        lines.append(f"Industry: {industry}")
    if _has_signal(lead):
        lines.append(f"Detected buying signal: {_signal_line(lead)}")
    else:
        # No signal: give the honest role-based reason, and forbid inventing one.
        lines.append(f"Reason for outreach (no buying signal detected): {_reason_line(lead)}")
        lines.append("Do not mention any news, event or 'recent activity'.")

    if channel == "linkedin":
        ask = (
            'Return ONLY minified JSON: {"body": "..."} where body is the connection note. '
            "No subject key."
        )
    else:
        ask = (
            'Return ONLY minified JSON: {"subject": "...", "body": "..."} where subject is '
            "the email subject and body is the email body."
        )
    lines.append(ask)
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Offline-safe fallback (no network) — keeps the pipeline running, never fabricates
# --------------------------------------------------------------------------
def _fallback_message(lead: dict, *, channel: str, language: str) -> dict:
    company = (lead.get("company_name") or "your team").strip()
    contact = (lead.get("contact_name") or "").strip()
    first = contact.split()[0] if contact else ""
    title = (lead.get("contact_title") or "").strip()
    has_sig = _has_signal(lead)
    signal = _signal_line(lead)
    sender = config.SENDER_NAME

    if language == "fr":
        greet = f"Bonjour {first}," if first else "Bonjour,"
        if has_sig:
            open_l = f"J'ai vu que {company} a une actualite recente: {signal}."
        else:
            role = f"votre role de {title} chez {company}" if title else f"votre travail chez {company}"
            open_l = f"Je vous contacte au sujet de {role}."
        value = f"{sender} aide des equipes comme la votre a obtenir des resultats concrets."
        cta = "Auriez vous 15 minutes pour un court echange cette semaine?"
        subject = f"{company}: un mot rapide"
        sign = f"Cordialement,\n{sender}"
    elif language == "ar":
        greet = f"مرحبا {first}," if first else "مرحبا,"
        if has_sig:
            open_l = f"لاحظت خبرا حديثا عن {company}: {signal}."
        else:
            role = f"دوركم كـ {title} في {company}" if title else f"عملكم في {company}"
            open_l = f"أتواصل معكم بخصوص {role}."
        value = f"يساعد {sender} فرقا مثل فريقكم على تحقيق نتائج ملموسة."
        cta = "هل لديكم 15 دقيقة لمكالمة قصيرة هذا الاسبوع؟"
        subject = f"{company}: كلمة سريعة"
        sign = f"مع التحية,\n{sender}"
    else:
        greet = f"Hi {first}," if first else "Hi there,"
        if has_sig:
            open_l = f"I noticed some recent activity at {company}: {signal}."
        else:
            role = f"your role as {title} at {company}" if title else f"your work at {company}"
            open_l = f"I am reaching out about {role}."
        # 'turn that into' needs an antecedent (the signal). With no signal the
        # open line is role-based, so use a self-contained value sentence.
        value = (f"{sender} helps teams like yours turn that into concrete results."
                 if has_sig else
                 f"{sender} helps teams like yours get concrete results faster.")
        cta = "Would you have 15 minutes for a quick call this week?"
        subject = f"Quick note for {company}"
        sign = f"Best,\n{sender}"

    if channel == "linkedin":
        body = f"{greet} {open_l} {value} {cta}"
        subject = None
    else:
        body = f"{greet}\n\n{open_l} {value}\n\n{cta}\n\n{sign}"
    return {"subject": subject, "body": body}


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------
def _generate_via_llm(lead: dict, *, channel: str, language: str,
                      learnings: dict | None, timeout: int = 60,
                      step: int = 1, angle: str | None = None) -> dict | None:
    """Call DeepSeek through prospector.llm. Returns parsed dict or None on any failure."""
    system = build_system_prompt(channel=channel, language=language,
                                 learnings=learnings, step=step, angle=angle,
                                 has_signal=_has_signal(lead))
    user = build_user_prompt(lead, channel=channel)
    try:
        data = llm.json_complete(user, system=system, timeout=timeout)
    except Exception as e:  # noqa: BLE001  -- network/parse failures fall back
        log.warning("outreach LLM failed (%s); using fallback", type(e).__name__)
        return None
    if not isinstance(data, dict):
        return None
    subject = data.get("subject")
    body = data.get("body") or data.get("message") or data.get("text")
    if not body:
        return None
    return {"subject": subject, "body": body}


def generate_message(lead: dict, *, channel: str = "email", language: str | None = None,
                     variant: str | None = None, learnings: dict | None = None,
                     timeout: int = 60, step: int = 1) -> dict:
    """Generate a signal-aware outreach message for a lead.

    Returns ``{"subject", "body", "language"}``. ``subject`` is None for linkedin.
    Output is fully sanitized (no em/en dash, no markdown). Falls back to a
    deterministic template if the LLM is unavailable, so this never raises.
    ``timeout`` bounds the LLM call (the web /draft path passes a tighter value
    so a slow DeepSeek cannot freeze a request thread).
    """
    channel = (channel or "email").lower()
    if channel not in ("email", "linkedin"):
        channel = "email"
    lang = resolve_language(lead, language, learnings)

    result = _generate_via_llm(lead, channel=channel, language=lang,
                               learnings=learnings, timeout=timeout,
                               step=step, angle=variant)
    if result is None:
        result = _fallback_message(lead, channel=channel, language=lang)

    body = clean_text(result.get("body"))
    if not body:
        # Last-resort guarantee of a usable body.
        body = clean_text(_fallback_message(lead, channel=channel, language=lang)["body"])

    if channel == "linkedin":
        subject = None
    else:
        subject = clean_text(result.get("subject"))
        if not subject:
            company = (lead.get("company_name") or "you").strip()
            subject = clean_text(f"Quick note for {company}")
        # Subjects are single-line.
        subject = subject.replace("\n", " ").strip()

    return {"subject": subject, "body": body, "language": lang}


# --------------------------------------------------------------------------
# Persistence
# --------------------------------------------------------------------------
def _lead_row(conn, lead_id: int) -> dict | None:
    """Fetch one display-ready lead row (same shape as db.list_leads) by id."""
    q = """SELECT l.*, c.name AS company_name, c.domain, c.industry, c.website,
                  ct.name AS contact_name, ct.title AS contact_title, ct.email AS contact_email,
                  ct.linkedin_url AS contact_linkedin, ct.language AS contact_language,
                  s.kind AS signal_kind, s.title AS signal_title, s.summary AS signal_summary,
                  s.url AS signal_url, s.signal_date
           FROM leads l
           JOIN companies c ON c.id=l.company_id
           LEFT JOIN contacts ct ON ct.id=l.contact_id
           LEFT JOIN signals s ON s.id=l.top_signal_id
           WHERE l.id=?"""
    row = conn.execute(q, (lead_id,)).fetchone()
    return dict(row) if row else None


def draft_for_lead(conn, lead_id: int, *, campaign_id: int | None = None,
                   channel: str = "email", step: int = 1,
                   variant: str | None = None, language: str | None = None,
                   learnings: dict | None = None, timeout: int = 60) -> int:
    """Generate a signal-aware draft for a lead and persist it as a draft message.

    Returns the new message id. Raises ValueError if the lead does not exist.
    """
    lead = _lead_row(conn, lead_id)
    if not lead:
        raise ValueError(f"lead {lead_id} not found")

    # Do-not-contact gate: never draft outreach to a suppressed contact OR a
    # suppressed company domain (so a contact-less lead is covered too). Honors
    # unsubscribes + manual DNC. Callers skip on this; the web flashes it.
    from .enrich import extract_domain
    dom = lead.get("domain") or extract_domain(lead.get("website"))
    if db.is_suppressed(conn, lead.get("contact_email")) or db.is_suppressed(conn, dom):
        raise SuppressedError(f"lead {lead_id} contact is on the do-not-contact list")

    # Idempotency: the web route can fire draft_for_lead twice for the same
    # (lead, channel). If a draft message already exists, return it instead of
    # inserting a duplicate.
    existing = conn.execute(
        "SELECT id FROM messages WHERE lead_id=? AND channel=? AND status='draft' "
        "ORDER BY id LIMIT 1",
        (lead_id, channel),
    ).fetchone()
    if existing is not None:
        return existing["id"]

    # If learnings not passed, fold in any stored "best outreach" knob (best-effort).
    if learnings is None:
        try:
            stored = db.get_learning(conn, "best_outreach")
            if stored and isinstance(stored.get("value"), dict):
                learnings = stored["value"]
        except Exception:  # noqa: BLE001
            learnings = None

    # First touch with no explicit variant: pick A/B, EXPLOITING the learned
    # winner when one exists (closing the optimize loop) and exploring otherwise.
    if step == 1 and variant is None:
        variant = _choose_variant(lead_id, learnings)

    msg = generate_message(lead, channel=channel, language=language,
                           variant=variant, learnings=learnings, timeout=timeout,
                           step=step)

    message_id = db.insert_message(conn, {
        "lead_id": lead_id,
        "campaign_id": campaign_id,
        "signal_id": lead.get("top_signal_id"),
        "channel": channel,
        "step": step,
        "subject": msg["subject"],
        "body": msg["body"],
        "language": msg["language"],
        "status": "draft",
        "variant": variant,
    })
    return message_id
