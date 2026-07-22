"""Signal contract shared by every detector.

A *signal* is a fresh, observable buying-intent event tied to a company (and
optionally a person). Detectors are free-first: they take an injected
``search_fn`` (SearXNG) and ``fetch_fn`` (scrape) and return ``Signal`` records.
They MUST NOT fabricate: if a field is unknown it stays None.

Persistence resolves the company/contact by name, creating them if needed, then
dedups the signal on (kind, url).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol, runtime_checkable

from .. import db

# Base intent weight per signal kind (0..1). Tuned so "money + people moving"
# signals outrank generic news. Detectors may override per-instance via strength.
KIND_STRENGTH: dict[str, float] = {
    "funding": 0.95,
    "leadership_change": 0.85,
    "job_change": 0.80,        # target person started a new role (new budget owner)
    "expansion": 0.80,         # new office / market / product launch
    "hiring": 0.70,            # hiring for roles that imply our solution
    "tech_adoption": 0.65,     # adopted / evaluating an adjacent tool
    "competitor_engagement": 0.75,
    "post_engagement": 0.55,   # engaged with relevant content
    "news": 0.45,              # generic company news (weakest)
}

VALID_KINDS = set(KIND_STRENGTH)


@dataclass
class Signal:
    kind: str
    title: str | None = None
    summary: str | None = None
    url: str | None = None
    source: str | None = None
    signal_date: str | None = None      # ISO date of the event (best-effort)
    strength: float | None = None       # override; defaults to KIND_STRENGTH[kind]
    # identity (resolved to ids at persist time)
    company_name: str | None = None
    company_domain: str | None = None
    company_extra: dict = field(default_factory=dict)  # industry/size/geo/website/linkedin
    contact_name: str | None = None
    contact_title: str | None = None
    contact_linkedin: str | None = None
    raw: Any = None

    def effective_strength(self) -> float:
        if self.strength is not None:
            return max(0.0, min(1.0, self.strength))
        return KIND_STRENGTH.get(self.kind, 0.5)


@runtime_checkable
class SignalSource(Protocol):
    name: str
    kind: str

    def detect(
        self,
        icp: dict,
        *,
        search_fn: Callable[..., Any],
        fetch_fn: Callable[..., Any] | None = None,
        limit: int = 20,
    ) -> list[Signal]:
        ...


def persist_signals(conn, signals: list[Signal]) -> dict:
    """Resolve company/contact, insert deduped signals. Returns counts."""
    inserted = 0
    companies = set()
    for sig in signals:
        if sig.kind not in VALID_KINDS:
            continue
        company_id = contact_id = None
        if sig.company_name:
            cdata = {"name": sig.company_name, "domain": sig.company_domain,
                     "source": sig.source}
            cdata.update({k: v for k, v in (sig.company_extra or {}).items() if v})
            company_id = db.upsert_company(conn, cdata)
            companies.add(company_id)
        if sig.contact_name and company_id:
            contact_id = db.upsert_contact(conn, {
                "company_id": company_id, "name": sig.contact_name,
                "title": sig.contact_title, "linkedin_url": sig.contact_linkedin,
                "source": sig.source,
            })
        sid = db.insert_signal(conn, {
            "company_id": company_id, "contact_id": contact_id, "kind": sig.kind,
            "title": sig.title, "summary": sig.summary, "url": sig.url,
            "source": sig.source, "signal_date": sig.signal_date,
            "strength": sig.effective_strength(), "raw": sig.raw,
        })
        if sid:
            inserted += 1
    return {"signals_persisted": inserted, "companies_touched": len(companies)}


def parse_date(value: str | None) -> str | None:
    """Best-effort ISO date; returns None if unparseable (never fabricate)."""
    if not value:
        return None
    try:
        from dateutil import parser as dtp
        dt = dtp.parse(value, fuzzy=True, default=datetime(2000, 1, 1, tzinfo=timezone.utc))
        if dt.year < 2015:  # likely a misparse, not a real recent signal date
            return None
        # A buying signal is a PAST event. Reject a future dateline (a snippet
        # typo or an LLM-hallucinated date) so a planned/non-event cannot score
        # as the freshest signal (recency_factor clamps a negative age to 0).
        # Mirrors deepen.py's d <= today guard, at the single detector choke point.
        if dt.date() > datetime.now(timezone.utc).date():
            return None
        return dt.date().isoformat()
    except Exception:
        return None


def replace(sig: Signal, **changes) -> Signal:
    return dataclasses.replace(sig, **changes)
