"""Shared entity extraction + ICP-relevance filtering for detectors.

Real SERP data is noisy: aggregator pages, listicles, profile databases, and
off-topic results pollute pure-regex extraction. This layer plays the role of a commercial intent product's
"AI agents" do: one batched LLM pass per detector turns raw results into clean,
relevance-gated entities (company / person / title / date), and falls back to a
caller-supplied heuristic when the LLM is unavailable.

Never fabricates: company is null when none is clearly the subject; irrelevant or
unparseable results are dropped.
"""

from __future__ import annotations

import logging
import os
from typing import Callable

from .. import config, llm

log = logging.getLogger("prospector.signals.extract")

# kind -> short instruction describing the event the company must be the subject of
_KIND_DESC = {
    "funding": "raised money / closed a funding round / sukuk / capital raise / investment INTO the company",
    "job_change": "a named person just started or was appointed to a new senior role at the company",
    "leadership_change": "a named person was appointed to a C-suite / top leadership role at the company",
    "hiring": "the company is actively hiring (job opening / careers / now hiring) for a role",
    "tech_adoption": "the company adopted / selected / deployed / migrated to / rolled out a tool or platform",
    "expansion": "the company is expanding: new office, new market, launch, new project, partnership",
    "news": "a concrete recent corporate event about the company (not a generic listicle or directory)",
    "competitor_engagement": "a company or person engaging with / mentioned alongside a competitor",
    "post_engagement": "a company or person posting about / engaging with the topic",
}

_MAX_ITEMS = 12  # cap per LLM call to bound tokens/cost

# Country / region / generic terms that are never a sellable prospect company.
# A signal about "Saudi Arabia opens its property market" is policy news, not a
# lead. This blacklist keeps geo/generic names out of the extracted companies.
_GEO_GENERIC = {
    "saudi arabia", "ksa", "uae", "united arab emirates", "gcc", "mena",
    "middle east", "gulf", "qatar", "kuwait", "bahrain", "oman", "egypt",
    "jordan", "lebanon", "iraq", "turkey", "riyadh", "jeddah", "mecca", "makkah",
    "medina", "dammam", "dubai", "abu dhabi", "sharjah", "doha", "kuwait city",
    "manama", "muscat", "cairo", "europe", "asia", "africa", "world", "global",
    "government", "ministry", "the company", "real estate", "property", "proptech",
    "vision 2030", "the kingdom", "kingdom of saudi arabia", "n/a", "none",
}


def is_real_company(name: str | None, icp: dict | None = None) -> bool:
    """Reject geo/region/generic names so they never become a prospect company."""
    if not name:
        return False
    n = name.strip().lower()
    if n in _GEO_GENERIC:
        return False
    n = n.removeprefix("the ").strip()
    if len(n) < 2 or n in _GEO_GENERIC:
        return False
    # an exact ICP geography is a place, not a company
    for geo in (icp or {}).get("geos", []) or []:
        if n == geo.strip().lower():
            return False
    return True


def _llm_disabled() -> bool:
    return os.environ.get("PROSPECTOR_LLM_EXTRACT", "1") in ("0", "false", "no")


def llm_extract(results: list[dict], *, kind: str, icp: dict) -> list[dict] | None:
    """Batched LLM extraction. Returns list aligned-by-meaning with the inputs:
    [{url, company, person, person_title, summary, date, relevant}], or None on
    failure so the caller can fall back to heuristics.
    """
    if not config.have_llm() or _llm_disabled() or not results:
        return None
    subset = results[:_MAX_ITEMS]
    lines = []
    for i, r in enumerate(subset):
        title = (r.get("title") or "").replace("\n", " ")[:200]
        desc = (r.get("description") or "").replace("\n", " ")[:300]
        lines.append(f"[{i}] TITLE: {title}\n    SNIPPET: {desc}")
    blob = "\n".join(lines)
    industries = ", ".join(icp.get("industries") or []) or "any"
    geos = ", ".join(icp.get("geos") or []) or "any"
    event = _KIND_DESC.get(kind, kind)
    prompt = (
        f"You filter B2B buying-signal search results. Signal kind = '{kind}': the company must be the "
        f"SUBJECT of an event where {event}.\n"
        f"Target ICP industries: {industries}. Target geographies: {geos}.\n\n"
        f"For EACH numbered result, extract:\n"
        f"- company: the organization that is the subject of the event (NOT the publisher, NOT an "
        f"aggregator/directory like Tracxn/Crunchbase/LinkedIn-jobs). null if no clear single company.\n"
        f"- person: a named individual central to the event, else null.\n"
        f"- person_title: that person's role, else null.\n"
        f"- date: ISO date (YYYY-MM-DD) if one appears, else null.\n"
        f"- summary: one concise factual sentence (no dashes).\n"
        f"- relevant: true ONLY if it is a real, specific '{kind}' event AND plausibly fits the ICP "
        f"industries/geographies. Mark false for listicles, company-profile/directory pages, ads, "
        f"unrelated topics, or when no real company is the subject.\n\n"
        f"Results:\n{blob}\n\n"
        f'Return JSON: {{"items":[{{"index":int,"company":str|null,"person":str|null,'
        f'"person_title":str|null,"date":str|null,"summary":str,"relevant":bool}}]}}'
    )
    try:
        data = llm.json_complete(prompt, max_tokens=1400, temperature=0.0)
    except Exception as e:  # noqa: BLE001
        log.warning("llm_extract failed kind=%s: %s", kind, type(e).__name__)
        return None
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        idx = it.get("index")
        if not isinstance(idx, int) or not (0 <= idx < len(subset)):
            continue
        src = subset[idx]
        company = (it.get("company") or "").strip() or None
        if not it.get("relevant") or not company or not is_real_company(company, icp):
            continue
        out.append({
            "url": src.get("url"),
            "title": src.get("title"),
            "company": company,
            "person": (it.get("person") or "").strip() or None,
            "person_title": (it.get("person_title") or "").strip() or None,
            "summary": (it.get("summary") or src.get("description") or "").strip() or None,
            "date": (it.get("date") or "").strip() or None,
            "relevant": True,
        })
    return out


def smart_extract(
    results: list[dict],
    *,
    kind: str,
    icp: dict,
    heuristic: Callable[[dict], dict | None],
) -> list[dict]:
    """LLM-first extraction with heuristic fallback. Returns clean entity dicts:
    {url, title, company, person, person_title, summary, date}.

    ``heuristic(result) -> {company, person?, person_title?, summary?, date?}|None``
    is the detector's own regex extractor, used when the LLM is off/unavailable.
    """
    llm_items = llm_extract(results, kind=kind, icp=icp)
    if llm_items is not None:
        return llm_items
    out = []
    seen: set[str] = set()
    for r in results:
        try:
            h = heuristic(r)
        except Exception:  # noqa: BLE001
            h = None
        if not h or not h.get("company") or not is_real_company(h["company"], icp):
            continue
        key = (h["company"].lower(), r.get("url") or "")
        if key in seen:
            continue
        seen.add(str(key))
        out.append({
            "url": r.get("url"),
            "title": r.get("title"),
            "company": h["company"],
            "person": h.get("person"),
            "person_title": h.get("person_title") or h.get("title"),
            "summary": h.get("summary") or r.get("description"),
            "date": h.get("date"),
        })
    return out
