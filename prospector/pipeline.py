"""End-to-end orchestrator: detect -> score -> enrich -> draft.

A *lead* is materialized for every company that has at least one signal, scored
in the context of an ICP. Companies with contacts get one lead per contact (the
person is the buyer); contact-less companies get a company-level lead so they
still surface for enrichment.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from . import db, icp as icp_mod
from .signals import registry

log = logging.getLogger("prospector.pipeline")

QUALIFY_THRESHOLD = 60.0   # score >= this and not disqualified -> 'qualified'
DRAFT_THRESHOLD = 60.0     # only draft outreach for leads at/above this


def _companies_with_signals(conn) -> list[dict]:
    rows = conn.execute(
        """SELECT DISTINCT c.* FROM companies c
           JOIN signals s ON s.company_id = c.id
           ORDER BY c.id"""
    ).fetchall()
    return [dict(r) for r in rows]


def _existing_lead(conn, company_id: int, contact_id: int | None, icp_id: int | None) -> dict | None:
    """Read the lead row by its natural key (NULL-safe), before any upsert."""
    row = conn.execute(
        "SELECT * FROM leads WHERE company_id=? AND contact_id IS ? AND icp_id IS ?",
        (company_id, contact_id, icp_id),
    ).fetchone()
    return dict(row) if row else None


def _drop_stale_placeholder(conn, company_id: int, icp_id: int | None) -> None:
    """Remove a company-level (contact-less) lead once real contact leads exist.

    The placeholder is created only so a contact-less company still surfaces for
    enrichment. After enrichment yields contacts, contact-level leads supersede it
    and the NULL-contact row would otherwise linger and double-count. We delete it
    only when it carries no message history (a drafted/contacted placeholder is a
    real human-facing artifact and is left untouched).
    """
    placeholder = conn.execute(
        "SELECT id FROM leads WHERE company_id=? AND contact_id IS NULL AND icp_id IS ?",
        (company_id, icp_id),
    ).fetchone()
    if not placeholder:
        return
    has_msg = conn.execute(
        "SELECT 1 FROM messages WHERE lead_id=? LIMIT 1", (placeholder["id"],)
    ).fetchone()
    if has_msg:
        return
    conn.execute("DELETE FROM leads WHERE id=?", (placeholder["id"],))
    conn.commit()


def score_company(conn, company: dict, icp_cfg: dict, icp_id: int | None) -> list[int]:
    """Create/update leads for one company. Returns affected lead ids."""
    signals = db.get_signals(conn, company_id=company["id"], limit=100)
    if not signals:
        return []
    contacts = db.get_contacts(conn, company["id"])
    targets = contacts if contacts else [None]
    lead_ids = []
    for contact in targets:
        contact_id = contact["id"] if contact else None
        res = icp_mod.score_lead(company, contact, signals, icp_cfg)
        computed_status = "new"
        if res.get("disqualified"):
            computed_status = "disqualified"
        elif res["score"] >= QUALIFY_THRESHOLD:
            computed_status = "qualified"
        top = res.get("top_signal") or {}

        # Read the pre-existing row BEFORE upserting so a human decision is never
        # clobbered. A status other than 'new' means a human progressed this lead;
        # we then preserve both their status and their reason.
        existing = _existing_lead(conn, company["id"], contact_id, icp_id)
        human_touched = bool(existing) and existing["status"] != "new"
        reason = existing["reason"] if human_touched else res["reason"]

        lead_id = db.upsert_lead(conn, {
            "company_id": company["id"],
            "contact_id": contact_id,
            "icp_id": icp_id,
            "score": res["score"], "icp_match": res["icp_match"],
            "signal_score": res["signal_score"], "recency_score": res["recency_score"],
            "top_signal_id": top.get("id"), "reason": reason,
        })
        # Only auto-advance fresh leads; human-progressed status survives the rescore.
        if not human_touched:
            db.update_lead_status(conn, lead_id, computed_status)
        lead_ids.append(lead_id)

    # Once real contact-level leads exist, drop the stale contact-less placeholder
    # (unless it already carries a drafted/sent message).
    if contacts:
        _drop_stale_placeholder(conn, company["id"], icp_id)
    return lead_ids


def add_known_lead(conn, *, name: str, website: str | None, icp_cfg: dict,
                   icp_id: int | None) -> int | None:
    """Add a company you already want to target (the 'I know who I want' path).

    No signal required: the company is upserted and a lead is created, scored on
    ICP fit alone (signal_score 0). It then flows through enrich + draft like any
    other lead. Returns the lead id (None if no name).
    """
    name = (name or "").strip()
    if not name:
        return None
    cid = db.upsert_company(conn, {"name": name, "website": (website or None),
                                   "source": "manual"})
    company = db.get_company(conn, cid)
    # Preserve a human-progressed lead on re-add: a duplicate submit must not
    # reset a 'booked'/'contacted' lead back to 'new' or clobber its reason.
    existing = _existing_lead(conn, cid, None, icp_id)
    human_touched = bool(existing) and existing["status"] != "new"
    res = icp_mod.score_lead(company, None, [], icp_cfg)
    reason = (existing["reason"] if human_touched
              else ("manually added target. " + (res.get("reason") or "")).strip())
    lead_id = db.upsert_lead(conn, {
        "company_id": cid, "icp_id": icp_id, "score": res["score"],
        "icp_match": res["icp_match"], "signal_score": 0.0, "recency_score": 0.0,
        "reason": reason,
    })
    if not human_touched:
        status = ("disqualified" if res.get("disqualified")
                  else "qualified" if res["score"] >= QUALIFY_THRESHOLD else "new")
        db.update_lead_status(conn, lead_id, status)
    return lead_id


def rescore(conn, icp_cfg: dict, icp_id: int | None = None) -> dict:
    """Recompute all leads for an ICP from current companies + signals."""
    affected = 0
    for company in _companies_with_signals(conn):
        affected += len(score_company(conn, company, icp_cfg, icp_id))
    return {"leads_scored": affected}


def run(
    conn,
    icp_cfg: dict,
    *,
    icp_id: int | None = None,
    search_fn,
    fetch_fn=None,
    limit: int = 20,
    detect: bool = True,
    deepen: bool = True,
    deepen_limit: int | None = None,
    resolve_social: bool = True,
    resolve_social_limit: int | None = None,
    do_enrich: bool = True,
    enrich_limit: int = 15,
    draft: bool = True,
    draft_limit: int = 20,
    campaign_id: int | None = None,
    channel: str = "email",
    learnings: dict | None = None,
) -> dict:
    """Full pipeline. Each stage is optional and fail-soft."""
    started = datetime.now(timezone.utc).isoformat()
    stats: dict = {"icp": icp_cfg.get("name")}

    # 1) DETECT
    if detect:
        stats["detect"] = registry.run_all(
            conn, icp_cfg, search_fn=search_fn, fetch_fn=fetch_fn, limit=limit
        )

    # 1b) DEEPEN top-N signals (full article body -> richer grounded summary) so
    # the draft stage below sees the specifics, not just the SERP snippet. Cost
    # is bounded by deepen_limit; needs a text fetch_fn; fully fail-soft.
    from . import config as _cfg
    n = _cfg.DEEPEN_LIMIT if deepen_limit is None else deepen_limit
    if deepen and fetch_fn is not None and n > 0:
        from .signals import deepen as deepen_mod
        try:
            stats["deepen"] = deepen_mod.deepen_signals(
                conn, icp_cfg, fetch_fn=fetch_fn, limit=n
            )
        except Exception as e:  # noqa: BLE001
            log.warning("deepen failed: %s", type(e).__name__)
            stats["deepen"] = {"error": type(e).__name__}

    # 1c) RESOLVE social signals to an actor company so company-less
    # post/competitor engagement signals become scoreable leads in this run.
    rs_n = _cfg.RESOLVE_SOCIAL_LIMIT if resolve_social_limit is None else resolve_social_limit
    if resolve_social and rs_n > 0:
        from .signals import social_resolve
        try:
            stats["resolve_social"] = social_resolve.resolve_social_companies(
                conn, icp_cfg, limit=rs_n
            )
        except Exception as e:  # noqa: BLE001
            log.warning("social resolve failed: %s", type(e).__name__)
            stats["resolve_social"] = {"error": type(e).__name__}

    # 2) SCORE (first pass, before enrichment)
    stats["score"] = rescore(conn, icp_cfg, icp_id)

    # 3) ENRICH top companies, then re-score (a real buyer changes ICP match)
    if do_enrich:
        from . import enrich as enrich_mod
        # enrich the highest-scoring companies that still lack a contact
        top = db.list_leads(conn, icp_id=icp_id, min_score=0, limit=enrich_limit * 3)
        seen: set[int] = set()
        company_ids: list[int] = []
        for lead in top:
            cid = lead["company_id"]
            if cid in seen:
                continue
            seen.add(cid)
            if not db.get_contacts(conn, cid):
                company_ids.append(cid)
            if len(company_ids) >= enrich_limit:
                break
        if company_ids:
            from . import people as _people
            try:
                stats["enrich"] = enrich_mod.run_enrichment(
                    conn, icp_cfg, search_fn=search_fn, fetch_fn=fetch_fn,
                    limit=enrich_limit, company_ids=company_ids,
                    resolve_website_fn=lambda n: _people.resolve_company_website(
                        n, search_fn=search_fn, fetch_fn=fetch_fn),
                )
            except Exception as e:  # noqa: BLE001
                log.warning("enrichment failed: %s", type(e).__name__)
                stats["enrich"] = {"error": type(e).__name__}
            stats["rescore"] = rescore(conn, icp_cfg, icp_id)

    # 4) DRAFT outreach for top, contacted-able leads without a draft yet
    if draft:
        from . import outreach as outreach_mod
        drafted = 0
        candidates = db.list_leads(conn, icp_id=icp_id, min_score=DRAFT_THRESHOLD, limit=draft_limit)
        for lead in candidates:
            if lead["status"] in ("disqualified", "contacted", "replied", "booked"):
                continue
            existing = db.list_messages(conn, lead_id=lead["id"], limit=1)
            if existing:
                continue
            try:
                outreach_mod.draft_for_lead(
                    conn, lead["id"], campaign_id=campaign_id, channel=channel,
                    learnings=learnings,
                )
                drafted += 1
            except Exception as e:  # noqa: BLE001
                log.warning("draft failed for lead %s: %s", lead["id"], type(e).__name__)
        stats["draft"] = {"drafted": drafted}

    db.record_run(conn, "pipeline", started, stats)
    return stats
