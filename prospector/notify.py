"""Telegram notifications to the operator.

A small httpx wrapper over the Telegram Bot API: split long text into <=4000
char chunks, never raise. All sends are fail-soft: if the bot token or user id
is missing, or any HTTP error occurs, we return False instead of crashing the
pipeline.

Client-facing text rule: no em-dash or en-dash anywhere in the digest. We use
plain hyphens, "to" for ranges, and periods for breaks.
"""

from __future__ import annotations

import io
import re

import httpx

from . import config, db

# Remaining banned dashes/bars (after the semantic en/em handling below) that
# must fold to a plain hyphen: figure-dash U+2012, horizontal-bar U+2015,
# minus-sign U+2212. en-dash U+2013 and em-dash U+2014 are handled separately
# (range "to" / spaced hyphen) to keep digest prose readable.
_BANNED_DASHES = re.compile("[‒―−]")

# Telegram hard-caps message text at 4096 chars; stay under it with margin.
_CHUNK = 4000
_TIMEOUT = 15


def _api(method: str) -> str:
    return f"https://api.telegram.org/bot{config.TELEGRAM_TOKEN}/{method}"


def _configured() -> bool:
    return bool(config.TELEGRAM_TOKEN and config.TELEGRAM_USER_ID)


def _chunk(text: str) -> list[str]:
    """Split text into <=_CHUNK pieces WITHOUT splitting a line mid-tag.

    Packs whole lines (preserving their "\\n" separators) up to ~_CHUNK chars so
    a balanced ``<b>..</b>`` line authored by _format_digest is never cut across
    a boundary (which would corrupt Telegram HTML and drop leads). A single line
    that is itself longer than _CHUNK (e.g. a non-digest blob with no newlines)
    falls back to raw _CHUNK slicing, so reassembly stays exact for that case.
    """
    if text == "":
        return [""]
    lines = text.split("\n")
    chunks: list[str] = []
    cur = ""  # current chunk being packed (already includes its separators)
    for line in lines:
        if len(line) > _CHUNK:
            # Oversized single line: flush what we have, then raw-slice it.
            if cur != "":
                chunks.append(cur)
                cur = ""
            for i in range(0, len(line), _CHUNK):
                chunks.append(line[i:i + _CHUNK])
            continue
        candidate = line if cur == "" else cur + "\n" + line
        if len(candidate) <= _CHUNK:
            cur = candidate
        else:
            # Adding this line would overflow: flush and start a new chunk.
            chunks.append(cur)
            cur = line
    if cur != "":
        chunks.append(cur)
    return chunks


def send(text: str, *, parse_mode: str = "HTML") -> bool:
    """Send a message to the configured chat, splitting into <=4000 char chunks.

    Returns False (never raises) if the token/user id is missing or any chunk
    fails to send. Returns True only when every chunk got a 2xx response.
    Chunks pack whole lines so an HTML tag is never split across a boundary.
    """
    if not _configured():
        return False
    text = text or ""
    chunks = _chunk(text)
    ok = True
    for chunk in chunks:
        try:
            r = httpx.post(
                _api("sendMessage"),
                json={
                    "chat_id": config.TELEGRAM_USER_ID,
                    "text": chunk,
                    "parse_mode": parse_mode,
                    "disable_web_page_preview": True,
                },
                timeout=_TIMEOUT,
            )
            if r.status_code != 200:
                ok = False
        except Exception:
            ok = False
    return ok


def send_document(filename: str, content: bytes, caption: str = "") -> bool:
    """Send a file to the configured chat via sendDocument multipart. Never raises."""
    if not _configured():
        return False
    try:
        r = httpx.post(
            _api("sendDocument"),
            data={"chat_id": config.TELEGRAM_USER_ID, "caption": caption},
            files={"document": (filename, io.BytesIO(content), "application/octet-stream")},
            timeout=max(_TIMEOUT, 30),
        )
        return r.status_code == 200
    except Exception:
        return False


def _no_dashes(s: str) -> str:
    """Strip the full banned-dash set from client-facing text (hard rule).

    En-dash becomes "to" (ranges) and em-dash becomes a spaced hyphen break to
    keep prose readable. The remaining banned characters (figure-dash U+2012,
    horizontal-bar U+2015, minus-sign U+2212) fold to a plain hyphen. Applied to
    upstream data so the digest we author never carries a forbidden dash even if
    a signal title or company name does.
    """
    s = s.replace("–", " to ")   # en-dash -> "to" for ranges
    s = s.replace("—", " - ")    # em-dash -> plain hyphen break
    s = _BANNED_DASHES.sub("-", s)    # figure-dash / horizontal-bar / minus -> hyphen
    s = s.replace("  ", " ")          # collapse the double spaces we just made
    return s.strip()


def _esc(value) -> str:
    """Minimal HTML escaping for Telegram HTML parse_mode (dash-safe)."""
    s = "" if value is None else str(value)
    s = _no_dashes(s)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _format_digest(leads: list[dict]) -> str:
    """Compact HTML digest of hot leads. No em-dash or en-dash anywhere."""
    n = len(leads)
    header = f"<b>Prospector hot leads ({n})</b>"
    lines = [header, ""]
    for ld in leads:
        company = _esc(ld.get("company_name") or "Unknown company")
        score = ld.get("score")
        try:
            score_txt = str(int(round(float(score)))) if score is not None else "n/a"
        except (TypeError, ValueError):
            score_txt = "n/a"
        lines.append(f"<b>{company}</b> score {score_txt}")

        kind = ld.get("signal_kind")
        title = ld.get("signal_title")
        if kind or title:
            sig = _esc(kind or "signal")
            if title:
                sig += f": {_esc(title)}"
            lines.append(sig)

        contact = ld.get("contact_name")
        if contact:
            ctitle = ld.get("contact_title")
            line = _esc(contact)
            if ctitle:
                line += f" ({_esc(ctitle)})"
            lines.append(line)

        lines.append("")
    return "\n".join(lines).rstrip()


def notify_hot_leads(conn, *, min_score: float = 60, limit: int = 10) -> tuple[int, bool]:
    """Pull hot leads from the db and push a compact digest to Telegram.

    Returns ``(count, ok)``: ``count`` = leads in the digest, ``ok`` = whether the
    Telegram send actually succeeded. Returns ``(0, True)`` when there are no
    qualifying leads (nothing to send is not a failure). The send is fail-soft (a
    transport/token failure does not raise), but ``ok`` is False in that case so a
    caller never reports a delivery that did not happen.
    """
    leads = db.list_leads(conn, min_score=min_score, limit=limit)
    if not leads:
        return 0, True
    ok = send(_format_digest(leads))
    return len(leads), ok
