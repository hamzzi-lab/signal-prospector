"""Inbound reply management: classify sentiment + draft a ready-to-send response.

This is the back half of the outreach loop. When a prospect replies, we:

  1. classify the reply sentiment (positive / neutral / negative / objection /
     unsubscribe / ooo) with a robust fallback to "neutral";
  2. draft a concise, human, call-oriented response (objection-aware, polite
     unsubscribe confirmation, language-matched en/ar/fr);
  3. persist the reply + draft for human approval and update message/lead state.

LLM use goes through prospector.llm (DeepSeek). Every call is wrapped so that an
offline run (no network / no key) degrades gracefully instead of crashing:
classification falls back to "neutral" and drafting falls back to a safe,
language-appropriate template. Tests monkeypatch llm.complete / llm.json_complete
to stay fully offline.

Client-facing rule: NO em-dash or en-dash anywhere in a draft. We post-process
every draft through ``strip_dashes`` (em/en-dash -> plain hyphen with sane
spacing) before it is ever stored or shown.
"""

from __future__ import annotations

import logging

from . import db, llm, outreach

log = logging.getLogger("prospector.reply")

# Canonical sentiment labels. "ooo" == out-of-office auto-reply.
SENTIMENTS = ("positive", "neutral", "negative", "objection", "unsubscribe", "ooo")
DEFAULT_SENTIMENT = "neutral"

# Sentiments that mean the prospect is engaging -> the lead is now "replied".
_ENGAGED = {"positive", "objection"}

SUPPORTED_LANGS = ("en", "ar", "fr")
DEFAULT_LANG = "en"

# Map loose / synonymous labels a model might emit onto the canonical set.
_LABEL_ALIASES = {
    "positive": "positive", "interested": "positive", "yes": "positive",
    "neutral": "neutral", "question": "neutral", "info": "neutral",
    "negative": "negative", "not interested": "negative", "no": "negative",
    "decline": "negative", "rejection": "negative",
    "objection": "objection", "concern": "objection", "pushback": "objection",
    "unsubscribe": "unsubscribe", "opt out": "unsubscribe", "opt-out": "unsubscribe",
    "remove": "unsubscribe", "stop": "unsubscribe",
    "ooo": "ooo", "out of office": "ooo", "out-of-office": "ooo",
    "auto reply": "ooo", "autoreply": "ooo", "vacation": "ooo",
}


# Unmistakable opt-out phrases (EN/FR/AR). A reply containing one is an explicit
# unsubscribe regardless of LLM availability, so the do-not-contact suppression
# is honored even when the LLM is offline (e.g. an API error). Multi-word
# phrases only (no bare "stop") so a non-opt-out reply is never mis-flagged.
_OPTOUT_PHRASES = (
    "unsubscribe", "remove me", "opt out", "opt-out", "take me off",
    "stop emailing", "stop contacting", "stop messaging", "do not contact",
    "don't contact", "remove from your list", "remove from the list",
    "no longer wish to hear", "no longer want to hear",
    # French
    "desabonn", "desinscri", "retirez-moi", "retirez moi", "ne plus me contacter",
    "ne me contactez plus", "ne plus recevoir",
    # Arabic
    "الغاء الاشتراك", "إلغاء الاشتراك", "ازالة من القائمة", "إزالة من القائمة",
    "توقف عن مراسلتي", "لا تراسلني",
)


def _looks_unsubscribe(text: str | None) -> bool:
    """True iff the reply text contains an unmistakable opt-out phrase."""
    t = (text or "").lower()
    return any(p in t for p in _OPTOUT_PHRASES)


def _normalize_lang(language: str | None) -> str:
    lang = (language or "").strip().lower()[:2]
    return lang if lang in SUPPORTED_LANGS else DEFAULT_LANG


def strip_dashes(text: str | None) -> str:
    """Remove every forbidden dash glyph from client-facing text.

    Delegates to the single shared hygiene implementation in ``prospector.outreach``
    so both modules strip the SAME set of characters: em-dash (U+2014), en-dash
    (U+2013), figure-dash (U+2012), horizontal-bar (U+2015), minus (U+2212), and
    faked double-hyphens. Kept as a thin wrapper because it is part of reply's
    public surface (imported by tests + the web layer).
    """
    return outreach.strip_dashes(text)


def clean_text(text: str | None) -> str:
    """Full client-facing sanitization (shared with outreach): markdown out,
    every forbidden dash out, whitespace tidied."""
    return outreach.clean_text(text)


def _empty(text: str | None) -> bool:
    return not (text and text.strip())


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------
def classify_reply(text: str) -> str:
    """Classify inbound reply sentiment. Robust fallback to "neutral".

    Returns one of SENTIMENTS. Any LLM error, empty input, or unknown label
    collapses to "neutral" so the pipeline never breaks on a bad reply.
    """
    if _empty(text):
        return DEFAULT_SENTIMENT
    # Deterministic opt-out floor: honor an explicit unsubscribe even when the
    # LLM is offline or mislabels it. Free-first and
    # compliance-critical (a missed opt-out keeps contacting a removed prospect).
    if _looks_unsubscribe(text):
        return "unsubscribe"
    try:
        data = llm.json_complete(
            "Classify the sentiment of this inbound sales reply into exactly one "
            "label. Respond as JSON {\"sentiment\": <label>} where label is one of: "
            "positive, neutral, negative, objection, unsubscribe, ooo (out-of-office "
            "auto-reply). Reply text: " + repr(text[:2000]),
            system=(
                "You label inbound B2B sales replies. positive=interested or wants "
                "to talk; objection=interested-but-raises-a-concern (price, timing, "
                "fit); negative=clear no; unsubscribe=asks to be removed/stop; "
                "ooo=automatic out-of-office reply; neutral=anything else. If unsure, "
                "use neutral. Never invent a different label."
            ),
            temperature=0.0,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("classify_reply llm failed: %s", type(e).__name__)
        return DEFAULT_SENTIMENT

    label = None
    if isinstance(data, dict):
        label = data.get("sentiment") or data.get("label")
    elif isinstance(data, str):
        label = data
    if not isinstance(label, str):
        return DEFAULT_SENTIMENT
    key = label.strip().lower()
    if key in SENTIMENTS:
        return key
    return _LABEL_ALIASES.get(key, DEFAULT_SENTIMENT)


# --------------------------------------------------------------------------
# Drafting
# --------------------------------------------------------------------------
_UNSUB_FALLBACK = {
    "en": ("Thank you for letting me know. I have removed you from this list and "
           "you will not receive further messages from me. Wishing you all the best."),
    "fr": ("Merci de me l'avoir signale. Je vous ai retire de cette liste et vous "
           "ne recevrez plus de messages de ma part. Je vous souhaite une excellente "
           "continuation."),
    "ar": ("شكراً على إبلاغي. "
           "لقد أزلتك من القائمة "
           "ولن تصلك أي رسائل أخرى "
           "مني. أتمنى لك التوفيق."),
}
_GENERIC_FALLBACK = {
    "en": ("Thanks for the reply. Would a short 15 minute call this week work to "
           "walk through how this could help your team? Happy to fit your calendar."),
    "fr": ("Merci pour votre reponse. Un court appel de 15 minutes cette semaine "
           "vous conviendrait-il pour en discuter? Je m'adapte a votre agenda."),
    "ar": ("شكراً على ردك. "
           "هل يناسبك اتصال "
           "قصير لمدة 15 دقيقة "
           "هذا الأسبوع للمناقشة؟ "
           "أنا مرن بحسب جدولك."),
}

_LANG_NAME = {"en": "English", "ar": "Arabic", "fr": "French"}


def _fallback_draft(sentiment: str, language: str) -> str:
    if sentiment == "unsubscribe":
        return clean_text(_UNSUB_FALLBACK.get(language, _UNSUB_FALLBACK["en"]))
    return clean_text(_GENERIC_FALLBACK.get(language, _GENERIC_FALLBACK["en"]))


def draft_reply(
    reply_text: str,
    *,
    lead: dict | None = None,
    original_message: str | None = None,
    icp: dict | None = None,
    language: str | None = None,
    sentiment: str | None = None,
) -> str:
    """Draft a concise, human response that moves toward a quick call.

    Behaviour by sentiment:
      - objection: acknowledge then address the concern, still propose a call.
      - unsubscribe: a short, polite removal confirmation (no pitch, no call).
      - everything else: a warm, specific nudge toward a short call.

    Language defaults to the lead's contact_language (then "en"); en/ar/fr are
    supported. The returned text is always dash-stripped (no em/en-dash).
    """
    lead = lead or {}
    lang = _normalize_lang(language or lead.get("contact_language") or lead.get("language"))
    sent = sentiment or classify_reply(reply_text)

    contact_name = lead.get("contact_name") or lead.get("name")
    company = lead.get("company_name") or lead.get("company")
    signal = lead.get("signal_title") or lead.get("signal_summary")
    goal = (icp or {}).get("goal") or "a short intro call"

    if sent == "unsubscribe":
        instruction = (
            "Write a short, polite confirmation that you are removing them from the "
            "list and they will get no further messages. Do NOT pitch. Do NOT ask "
            "for a call. One or two sentences."
        )
    elif sent == "objection":
        instruction = (
            "They are interested but raised a concern or objection. Acknowledge it "
            "briefly and sincerely, address it in one or two sentences, then propose "
            "a short 15 minute call to go deeper. Keep it under 90 words."
        )
    elif sent == "negative":
        instruction = (
            "They declined. Respond graciously, leave the door open without pushing, "
            "and offer to reconnect later. Do not hard-sell. Two or three sentences."
        )
    elif sent == "ooo":
        instruction = (
            "This is an out-of-office auto-reply. Write a brief note saying you will "
            "follow up after they are back, no pressure. One or two sentences."
        )
    else:  # positive / neutral
        instruction = (
            "Respond warmly and concretely, then propose a short 15 minute call this "
            "week to walk them through it. Keep it under 80 words."
        )

    context_lines = [f"Inbound reply from the prospect: {reply_text[:1500]!r}"]
    if original_message:
        context_lines.append(f"Our original outreach was: {original_message[:600]!r}")
    if contact_name:
        context_lines.append(f"Contact name: {contact_name}")
    if company:
        context_lines.append(f"Company: {company}")
    if signal:
        context_lines.append(f"Relevant trigger we noticed: {signal}")
    context_lines.append(f"Our goal: {goal}")

    prompt = (
        instruction
        + "\n\nContext:\n"
        + "\n".join(context_lines)
        + f"\n\nWrite ONLY the reply body in {_LANG_NAME.get(lang, 'English')}. "
        "Be human and specific, no corporate filler, no subject line, no signature "
        "placeholder. Do NOT use any em-dash or en-dash characters; use a plain "
        "hyphen, the word 'to' for ranges, and a period for breaks."
    )
    system = (
        "You are a helpful, concise B2B sales rep writing a one-to-one reply. You "
        "never fabricate facts, prices, names, or dates. You never use em-dash or "
        "en-dash. You write in the requested language only."
    )

    try:
        text = llm.complete(prompt, system=system, temperature=0.5, max_tokens=400)
    except Exception as e:  # noqa: BLE001
        log.debug("draft_reply llm failed: %s", type(e).__name__)
        return _fallback_draft(sent, lang)

    if _empty(text):
        return _fallback_draft(sent, lang)
    cleaned = clean_text(text)
    if _empty(cleaned):
        return _fallback_draft(sent, lang)
    return cleaned


# --------------------------------------------------------------------------
# Ingest (classify -> draft -> persist)
# --------------------------------------------------------------------------
def ingest_reply(
    conn,
    *,
    message_id: int | None = None,
    lead_id: int | None = None,
    text: str,
    channel: str = "email",
) -> int:
    """Classify, draft, and persist an inbound reply. Returns the reply id.

    Side effects:
      - inserts a row in ``replies`` (sentiment + draft + draft_status='pending');
      - if ``message_id`` given, marks that message replied=1 + reply_sentiment;
      - if the prospect is engaging (positive/objection) and ``lead_id`` is known,
        moves the lead status to "replied".
    """
    sentiment = classify_reply(text)

    # Pull lead context (language, names, signal) for a sharper draft, if known.
    # Load the lead DIRECTLY by id with its display join (company + contact +
    # top-signal). A score-ranked list could drop a low-scored lead and starve
    # the draft of personalization; a by-id join never does.
    lead = None
    if lead_id is not None:
        try:
            lead = outreach._lead_row(conn, lead_id)
            if lead is None:
                lead = db.get_lead(conn, lead_id)
        except Exception as e:  # noqa: BLE001
            log.debug("ingest_reply lead lookup failed: %s", type(e).__name__)
            lead = db.get_lead(conn, lead_id)

    original_message = None
    if message_id is not None:
        try:
            row = conn.execute(
                "SELECT body, language FROM messages WHERE id=?", (message_id,)
            ).fetchone()
            if row is not None:
                original_message = row["body"]
        except Exception as e:  # noqa: BLE001
            log.debug("ingest_reply message lookup failed: %s", type(e).__name__)

    draft = draft_reply(
        text,
        lead=lead,
        original_message=original_message,
        sentiment=sentiment,
    )

    reply_id = db.insert_reply(conn, {
        "message_id": message_id,
        "lead_id": lead_id,
        "channel": channel,
        "text": text,
        "sentiment": sentiment,
        "draft_reply": draft,
        "draft_status": "pending",
    })

    if message_id is not None:
        db.update_message(conn, message_id, replied=1, reply_sentiment=sentiment)

    if lead_id is not None and sentiment in _ENGAGED:
        db.update_lead_status(conn, lead_id, "replied",
                              reason=f"inbound reply: {sentiment}")

    # An unsubscribe halts the sequence and adds the contact to do-not-contact.
    if lead_id is not None and sentiment == "unsubscribe":
        db.update_lead_status(conn, lead_id, "disqualified", reason="unsubscribe")
        db.suppress_lead(conn, lead_id, reason="unsubscribe")

    return reply_id
