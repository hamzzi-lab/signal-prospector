"""Technology-adoption buying-signal detector.

A company that just adopted / selected / deployed a tool is actively investing in
its stack, which is a real buying-intent signal (and the place adjacent tools get
bought next). Free-first SearXNG discovery; the company is the proper noun before
an adoption verb ("Acme selects X", "ROSHN migrates to Y"). Never fabricates: a
result with no clear company subject is skipped, not invented.

Mirrors the funding detector's shape (LLM-first via extract.smart_extract, regex
heuristic as the offline fallback) and reuses its company-span tidier.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from . import base, extract
from .base import Signal
from .funding import (_PRE_VERB_BLOCKERS, _clean_title, _extract_date,
                      _first_match, _strip_leading_clause, _tidy_company)

log = logging.getLogger("prospector.signals.tech_adoption")

# Terms appended to ICP fields to build discovery queries.
_ADOPTION_TERMS = (
    "adopts", "selects", "deploys", "implements", "migrates to", "rolls out",
    "partners with", "goes live with", "chooses",
)

# Verbs marking "<Company> <verb> <tool>"; the entity before the verb is the
# adopter. Longest first so multi-word verbs win over substrings.
_ADOPTION_VERBS = sorted([
    "adopts", "adopted", "selects", "selected", "deploys", "deployed",
    "implements", "implemented", "migrates to", "migrated to", "rolls out",
    "rolled out", "partners with", "partnered with", "goes live with",
    "chooses", "chose", "switches to", "switched to", "integrates", "integrated",
    "picks", "picked", "taps", "standardizes on", "standardized on",
], key=len, reverse=True)

_VERB_RE = re.compile(r"\b(" + "|".join(re.escape(v) for v in _ADOPTION_VERBS) + r")\b",
                      re.IGNORECASE)


def extract_company(title: str, summary: str | None = None) -> str | None:
    """Pull the adopting company from an adoption headline (None on failure)."""
    for text in (title, summary):
        cleaned = _clean_title(text or "")
        if not cleaned:
            continue
        m = _VERB_RE.search(cleaned)
        if not m:
            continue
        # Drop a leading subordinate clause ("As X booms, RealCo adopts ..." ->
        # "RealCo"), and reject when the token right before the verb is a
        # connector/pronoun ("...that adopted", "...it adopted") so we never
        # fabricate "The startup" / "Why it" from a generic headline.
        before = _strip_leading_clause(cleaned[: m.start()])
        pre_words = re.findall(r"[A-Za-z][\w&'.-]*", before)
        if pre_words and pre_words[-1].lower() in _PRE_VERB_BLOCKERS:
            continue
        company = _tidy_company(before)
        if company:
            return company
    return None


def _build_queries(icp: dict, *, max_queries: int = 8) -> list[str]:
    industries = icp.get("industries") or []
    keywords = icp.get("keywords") or []
    geos = icp.get("geos") or []
    seeds = icp.get("seed_companies") or []
    competitors = icp.get("competitors") or []

    queries: list[str] = []
    for name in list(seeds) + list(competitors):
        if name:
            queries.append(f'"{name}" selects OR adopts OR deploys')

    geo = geos[0] if geos else None
    bases = list(industries) + list(keywords) or [None]
    for b in bases:
        for term in _ADOPTION_TERMS:
            parts = [p for p in (b, term, geo) if p]
            if parts:
                queries.append(" ".join(parts))

    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        key = q.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(q)
        if len(out) >= max_queries:
            break
    return out


class TechAdoptionDetector:
    name = "tech_adoption"
    kind = "tech_adoption"

    def detect(self, icp: dict, *, search_fn: Callable[..., Any],
               fetch_fn: Callable[..., Any] | None = None, limit: int = 20) -> list[Signal]:
        icp = icp or {}
        queries = _build_queries(icp)
        per_query = max(5, (limit // max(1, len(queries))) if queries else limit)
        industries = icp.get("industries") or []
        geos = icp.get("geos") or []

        raw: list[dict] = []
        seen_urls: set[str] = set()
        for query in queries:
            try:
                results = search_fn(query, limit=per_query, time_range="month",
                                    language="en") or []
            except Exception as e:  # noqa: BLE001
                log.warning("tech_adoption search failed for %r: %s",
                            query[:60], type(e).__name__)
                continue
            for r in results:
                if not isinstance(r, dict):
                    continue
                url = (r.get("url") or "").strip()
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                raw.append(r)
                if len(raw) >= limit:
                    break
            if len(raw) >= limit:
                break

        try:
            entities = extract.smart_extract(raw, kind=self.kind, icp=icp,
                                             heuristic=self._heuristic)
        except Exception as e:  # noqa: BLE001
            log.warning("tech_adoption smart_extract failed: %s", type(e).__name__)
            entities = []

        signals: list[Signal] = []
        seen: set[tuple[str, str]] = set()
        for ent in entities:
            company = (ent.get("company") or "").strip()
            url = (ent.get("url") or "").strip()
            if not company:
                continue
            key = (company.lower(), url)
            if key in seen:
                continue
            seen.add(key)
            title = ent.get("title")
            summary = ent.get("summary")
            blob = f"{title or ''} {summary or ''}"
            signals.append(Signal(
                kind="tech_adoption", title=title, summary=summary, url=url or None,
                source="searxng:tech_adoption",
                signal_date=base.parse_date(ent.get("date")),
                company_name=company,
                company_extra={"industry": _first_match(blob, industries),
                               "hq_geo": _first_match(blob, geos)},
            ))
            if len(signals) >= limit:
                break
        return signals

    @staticmethod
    def _heuristic(result: dict) -> dict | None:
        if not isinstance(result, dict):
            return None
        title = (result.get("title") or "").strip()
        summary = (result.get("description") or "").strip()
        company = extract_company(title, summary)
        if not company:
            return None
        return {"company": company, "summary": summary or None,
                "date": _extract_date(title, summary)}


detector = TechAdoptionDetector()
