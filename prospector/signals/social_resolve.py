"""Social-signal company resolution (P3.3) -- unlock competitor_engagement.

The social detector surfaces post_engagement / competitor_engagement signals but
usually cannot say WHICH company authored the post, so they persist with
company_id NULL and never become leads. This pass identifies the ORGANIZATION
that authored/acted in the post (a potential buyer) and links the signal to it,
so the next rescore materializes a lead.

The actor is the prospect, not the subject: a competitor_engagement post MENTIONS
a competitor (e.g. the account commenting on a competitor's launch), but the buyer
is the account doing the commenting. So the resolver is asked for the author/actor
org and the result is hard-filtered against the ICP's competitors and against
geo/generic terms. Never fabricates: an unresolved/unclear post is left unlinked.

Cost is bounded by ``limit`` and LLM availability. Mark-only-on-verdict (mirrors
deepen): a signal the resolver returned a verdict for is marked attempted (even if
no company) so it is not re-queried; a signal with NO verdict (LLM error) is left
pending for a cheap retry. When the LLM is unavailable the pass bails before
touching any row.

Precision vs fit (live-measured): hard guards prevent FABRICATION/LEAKAGE -- an ICP
competitor in any surface form (containment-aware), a social platform name, a
geo/generic term, or an individual person are never linked. ICP FIT, by contrast,
is the scorer's job, not the resolver's: a correctly-identified but off-industry
org (e.g. a media outlet or portal) is linked but scores low on ICP match, so it
stays a low-priority lead and is never auto-drafted (draft threshold). So
resolution favors recall (catch real prospects like a developer engaging with a
competitor) and lets scoring rank fit, rather than over-filtering and dropping real
buyers. Note: competitor_engagement quality depends on how distinctive the
competitor name is (an ambiguous name surfaces unrelated posts upstream).
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Callable

from .. import config, db, llm
from .extract import is_real_company

log = logging.getLogger("prospector.signals.social_resolve")

_MAX_ITEMS = 12   # per LLM call, to bound tokens/cost

# Social platform / host names are never a prospect company. is_real_company only
# rejects geo/generic terms, so a resolver that returns the platform itself
# ("LinkedIn", "Reddit", ...) would otherwise leak in as a lead.
_PLATFORM_NAMES = {
    "linkedin", "twitter", "x", "youtube", "reddit", "facebook", "meta",
    "instagram", "tiktok", "threads", "telegram", "whatsapp", "snapchat",
    "pinterest", "medium", "substack", "google", "googlenews",
}


def _llm_disabled() -> bool:
    return os.environ.get("PROSPECTOR_LLM_EXTRACT", "1") in ("0", "false", "no")


def _is_competitor(cand_norm: str, competitors_norm: set[str]) -> bool:
    """True if a resolved name is an ICP competitor in ANY surface form.

    Exact-equality is not enough: the production model routinely returns a
    competitor with a suffix/fuller branding ("ROSHN" -> "ROSHN Group",
    "Roshn Real Estate"). We reject on containment in either direction so a
    competitor never leaks in as a prospect. Over-blocking a rare lookalike is
    the safe trade vs. ever drafting outreach to the competitor itself."""
    if not cand_norm:
        return False
    for c in competitors_norm:
        if len(c) < 3:          # too short to match safely; require exact
            if cand_norm == c:
                return True
            continue
        if cand_norm == c or c in cand_norm or cand_norm in c:
            return True
    return False


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _llm_resolve(signals: list[dict], icp: dict) -> dict[int, str | None]:
    """Identify the actor organization per social post. Returns {signal_id:
    company|None}; a signal id is ABSENT from the map when the LLM did not return
    a verdict for it (so the caller can leave it pending). Chunked to bound cost.
    """
    if not config.have_llm() or _llm_disabled() or not signals:
        return {}
    competitors = ", ".join(icp.get("competitors") or []) or "none"
    industries = ", ".join(icp.get("industries") or []) or "any"
    out: dict[int, str | None] = {}
    for start in range(0, len(signals), _MAX_ITEMS):
        chunk = signals[start:start + _MAX_ITEMS]
        lines = []
        for i, s in enumerate(chunk):
            txt = ((s.get("title") or "") + " " + (s.get("summary") or "")).strip()[:300]
            lines.append(f"[{i}] {txt}\n    URL: {s.get('url') or ''}")
        prompt = (
            "Each item is a social post (with its URL) from our market. For each, identify the "
            "ORGANIZATION that is the AUTHOR / account of the post -- a potential customer.\n"
            "Strong hints for the author:\n"
            "- The URL handle or company slug usually IS the author "
            "(linkedin.com/company/<slug>, x.com/<handle>, twitter.com/<handle>).\n"
            "- The text often shows the author as 'Display Name (@handle)'. Return the display name.\n"
            "The author IS a valid prospect even when the post talks about or tags a competitor; "
            "extract the AUTHOR org, not the org being discussed.\n"
            "Return null when:\n"
            "- the author is an individual PERSON, not an organization (return null, not the name);\n"
            "- the org is clearly OUTSIDE the target industries (e.g. a sports league or club, a "
            "news/media outlet, an entertainment or government account) -- even if it mentions our space;\n"
            "- you genuinely cannot identify an author organization.\n"
            f"NEVER return a competitor (competitors: {competitors}), a generic/industry term, a "
            f"country, a city, or a platform name (LinkedIn, X, Reddit, YouTube...). "
            f"Target industries: {industries}.\n\n"
            f"Posts:\n" + "\n".join(lines) + "\n\n"
            'Return JSON: {"items":[{"index":int,"company":str|null}]}'
        )
        try:
            data = llm.json_complete(prompt, max_tokens=700, temperature=0.0)
        except Exception as e:  # noqa: BLE001 - a chunk failure leaves its rows pending
            log.warning("social resolve chunk failed: %s", type(e).__name__)
            continue
        items = data.get("items") if isinstance(data, dict) else None
        if not isinstance(items, list):
            continue
        for it in items:
            if not isinstance(it, dict):
                continue
            idx = it.get("index")
            if not isinstance(idx, int) or not (0 <= idx < len(chunk)):
                continue
            out[chunk[idx]["id"]] = (it.get("company") or "").strip() or None
    return out


def resolve_social_companies(
    conn,
    icp: dict,
    *,
    resolve_fn: Callable[[list[dict], dict], dict[int, str | None]] | None = None,
    limit: int = 20,
) -> dict:
    """Resolve + link the actor company for company-less social signals.

    ``resolve_fn(rows, icp) -> {signal_id: company|None}`` defaults to
    :func:`_llm_resolve`; injected in tests. Returns
    ``{attempted, resolved, pending}``.
    """
    if resolve_fn is None and (not config.have_llm() or _llm_disabled()):
        return {"attempted": 0, "resolved": 0, "pending": 0, "skipped": "llm_unavailable"}
    resolver = resolve_fn or _llm_resolve
    rows = db.list_unresolved_social_signals(conn, limit=limit)
    if not rows:
        return {"attempted": 0, "resolved": 0, "pending": 0}

    mapping = resolver(rows, icp) or {}
    competitors = {db.normalize_name(c) for c in (icp.get("competitors") or []) if c}

    attempted = resolved = pending = 0
    for sig in rows:
        sid = sig["id"]
        if sid not in mapping:
            pending += 1   # resolver gave no verdict (error/throttle) -> retry next run
            continue
        name = (mapping.get(sid) or "").strip()
        norm = db.normalize_name(name) if name else ""
        updates: dict = {"company_resolved_at": _now()}
        if (name and is_real_company(name, icp)
                and norm not in _PLATFORM_NAMES
                and not _is_competitor(norm, competitors)):
            # reuse an existing company instead of inserting a near-duplicate, so a
            # company's social + other signals land on one lead: exact name match
            # first, then a safe fuzzy match (handles "Qetaifan" vs "Qetaifan
            # Projects" from LLM-resolved names). Only insert when neither hits.
            existing = db.find_company(conn, name) or db.find_company_fuzzy(conn, name)
            company_id = (existing["id"] if existing
                          else db.upsert_company(conn, {
                              "name": name, "source": sig.get("source") or "social"}))
            updates["company_id"] = company_id
            resolved += 1
        db.update_signal(conn, sid, **updates)
        attempted += 1
    return {"attempted": attempted, "resolved": resolved, "pending": pending}
