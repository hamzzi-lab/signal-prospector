"""Automatic multi-step outreach sequences (cadences).

The promise here is "no sequences to build": the agent follows up on its own.
Prospector mirrors that with a default cadence and a scheduler that drafts the next
step for a contacted, not-yet-replied lead once the previous step's SEND is old
enough. It stops the moment a lead engages (reply / booked) or is disqualified,
and is idempotent (never drafts the same step twice).

Drafts only, never sends: each follow-up lands as a 'draft' message the human
approves, exactly like the first touch.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from . import db, outreach

log = logging.getLogger("prospector.sequences")

# day_offset = days to wait AFTER the previous step was sent before drafting this
# one. Step 1 is the initial touch (handled by the pipeline); the scheduler owns
# steps 2+. angle steers the copy's framing (see outreach.build_system_prompt).
DEFAULT_CADENCE = [
    {"step": 1, "channel": "email", "day_offset": 0, "angle": "intro"},
    {"step": 2, "channel": "email", "day_offset": 3, "angle": "follow_up_value"},
    {"step": 3, "channel": "linkedin", "day_offset": 7, "angle": "soft_breakup"},
]


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _latest_sent(conn, lead_id: int):
    """Latest SENT message that has NOT been replied to. A reply on the last
    touch (negative / neutral / out-of-office, which do not flip the lead off
    'contacted') stops the sequence: replied=0 excludes it."""
    return conn.execute(
        "SELECT * FROM messages WHERE lead_id=? AND status='sent' AND replied=0 "
        "ORDER BY step DESC, id DESC LIMIT 1",
        (lead_id,),
    ).fetchone()


def run_followups(conn, *, cadence=None, draft_fn=None, learnings=None,
                  now: datetime | None = None, limit: int = 500) -> dict:
    """Draft the next cadence step for every eligible contacted lead.

    Eligible = status 'contacted', the latest SENT touch is unanswered and at
    least the next step's day_offset old, and no later-step message already
    exists (a pending or skipped follow-up pauses the sequence). The next step
    follows the cadence ORDER, not last+1, so configured gaps are honored.
    Stops on any reply (engaged leads leave 'contacted'; a negative/neutral/ooo
    reply sets replied=1, which _latest_sent excludes). Returns counts.
    """
    cadence = sorted(cadence or DEFAULT_CADENCE, key=lambda c: c["step"])
    draft_fn = draft_fn or outreach.draft_for_lead
    now = now or datetime.now(timezone.utc)

    drafted = considered = 0
    for lead in db.list_leads(conn, status="contacted", limit=limit):
        last = _latest_sent(conn, lead["id"])
        if not last:
            continue                                  # nothing live to follow up
        considered += 1
        step_cfg = next((c for c in cadence if c["step"] > last["step"]), None)
        if not step_cfg:
            continue                                  # sequence exhausted
        # A later-step message already exists (pending draft, or a skipped one):
        # do not pile on another -> the sequence waits for the human / is paused.
        if conn.execute("SELECT 1 FROM messages WHERE lead_id=? AND step>? LIMIT 1",
                        (lead["id"], last["step"])).fetchone():
            continue
        sent_at = _parse_dt(last["sent_at"])
        if sent_at is None or (now - sent_at).days < step_cfg["day_offset"]:
            continue
        try:
            draft_fn(conn, lead["id"], channel=step_cfg["channel"],
                     step=step_cfg["step"], variant=step_cfg.get("angle"),
                     learnings=learnings)
            drafted += 1
        except Exception as e:  # noqa: BLE001 - one bad lead must not stop the sweep
            log.warning("followup draft failed for lead %s: %s",
                        lead["id"], type(e).__name__)
    return {"drafted": drafted, "considered": considered}
