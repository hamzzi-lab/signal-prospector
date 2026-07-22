"""Funding-round buying-signal detector (the strongest intent).

A company that just raised money has fresh budget and a mandate to spend it,
which is the highest-converting B2B prospecting signal. This detector queries
the free SearXNG ``search_fn`` for recent funding headlines built from the ICP,
then heuristically extracts the company that raised from each headline.

Free-first and never-fabricate:
- Discovery is the injected ``search_fn`` only (SearXNG); no paid APIs.
- If a company name cannot be extracted from a result, the result is SKIPPED.
  We never invent a company, date, or amount.
- An optional LLM refinement path exists but is OFF by default (env-gated), so
  offline tests run with pure heuristics and no network.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Callable

from .. import config
from . import base, extract
from .base import Signal, parse_date

log = logging.getLogger("prospector.signals.funding")

# Funding terms appended to ICP fields to build discovery queries.
_FUNDING_TERMS = (
    "raises",
    "Series A",
    "Series B",
    "secures funding",
    "closes round",
    "raises investment",
    "funding round",
)

# Verbs that signal "<Company> <verb> <money/round>"; the entity before the verb
# is the company that raised. Ordered roughly by how strongly they imply funding.
_FUNDING_VERBS = (
    "raises",
    "raised",
    "secures",
    "secured",
    "closes",
    "closed",
    "lands",
    "landed",
    "bags",
    "bagged",
    "nets",
    "netted",
    "scores",
    "scored",
    "snags",
    "snagged",
    "pulls in",
    "pulled in",
)

# Leading noise we strip from a headline before extracting the company.
_LEAD_NOISE = re.compile(
    r"^\s*(?:breaking|exclusive|update|report|just\s+in)\s*[:\-|]\s*",
    re.IGNORECASE,
)

# Tokens that, if they are the whole "company", mean we failed to extract a real
# entity. We skip rather than fabricate.
_STOPWORDS = {
    "the", "a", "an", "this", "that", "it", "they", "we", "you", "he", "she",
    "startup", "company", "firm", "fund", "investor", "investors",
}

# Generic/collective plurals: a headline like "Saudi startups raise $5M" names a
# category, not a company. If the span before the verb is just a (capitalized)
# adjective/geo + one of these, with no real proper-noun token, we reject rather
# than fabricate a company called "Saudi startups".
_COLLECTIVE_PLURALS = {
    "startups", "companies", "firms", "developers", "investors", "founders",
    "businesses", "brands", "players", "lenders", "banks", "funds", "vcs",
    "enterprises", "ventures", "operators", "providers", "vendors", "makers",
}

# Leading subordinate clause introducers. "As Saudi proptech booms, Acme raises"
# -> we drop "As Saudi proptech booms," so only the head noun phrase "Acme"
# (closest to the verb) is treated as the company.
_SUBORDINATORS = {
    "as", "while", "when", "after", "before", "although", "though", "because",
    "since", "if", "whereas", "amid", "amidst", "despite", "following", "given",
    "with", "now", "meanwhile",
}

# If the word immediately before the funding verb is one of these connectors,
# the headline is describing something OTHER than "<Company> <verb> money"
# (e.g. "...no company that raised anything"), so we reject rather than fabricate.
_PRE_VERB_BLOCKERS = {
    "that", "which", "who", "whom", "company", "startup", "firm", "fund",
    "no", "any", "every", "questions", "concerns", "eyebrows", "doubts",
    "it", "they", "we", "i", "and", "or", "but", "as", "while", "when",
}

# A date-ish fragment we can pass to base.parse_date if present in the snippet.
_DATE_RE = re.compile(
    r"\b("
    r"\d{4}-\d{2}-\d{2}"                                   # 2026-06-01
    r"|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}"                    # 1 June 2026
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}"                  # June 1, 2026
    r")\b"
)


def _clean_title(title: str) -> str:
    return _LEAD_NOISE.sub("", title or "").strip()


def _verb_pattern() -> re.Pattern:
    # Longest verbs first so multi-word verbs ("pulls in") win over substrings.
    verbs = sorted(_FUNDING_VERBS, key=len, reverse=True)
    alt = "|".join(re.escape(v) for v in verbs)
    return re.compile(r"\b(" + alt + r")\b", re.IGNORECASE)


_VERB_PATTERN = _verb_pattern()


def _strip_leading_clause(before: str) -> str:
    """Drop a leading subordinate clause so only the head noun phrase remains.

    "As Saudi proptech booms, Acme Proptech" -> "Acme Proptech". We only trim
    when the span begins with a subordinator AND contains a comma, so legitimate
    company names that merely contain a comma ("Acme, Inc.") are left intact.
    """
    if "," not in before:
        return before
    first_word = re.findall(r"[A-Za-z][\w&'.-]*", before)
    if first_word and first_word[0].lower() in _SUBORDINATORS:
        # Keep only the segment after the LAST comma (the head noun phrase that
        # sits immediately before the funding verb).
        return before.rsplit(",", 1)[-1]
    return before


def _is_collective_plural(words: list[str]) -> bool:
    """True if the span is a generic category ("Saudi startups") not a company.

    The head noun (last token) is a collective plural and no token is a real
    proper noun (every word is either the collective head, a stopword, or a
    plain adjective/geo). We never fabricate a company from a category headline.
    """
    if not words:
        return False
    head = words[-1].lower().strip(".,")
    if head not in _COLLECTIVE_PLURALS:
        return False
    # If any *other* token is itself a collective/stopword-free standalone proper
    # noun (e.g. a brand), we would have a real company; but a category headline
    # is only adjectives/geos + the plural head. Treat all-caps acronyms as real.
    for w in words[:-1]:
        wl = w.lower().strip(".,")
        if w.isupper() and len(w) >= 2:
            return False  # an acronym brand token -> not a generic category
        if wl in _COLLECTIVE_PLURALS or wl in _STOPWORDS:
            continue
        # A leading Capitalized adjective/geo (Saudi, Gulf, European) is generic;
        # it does not rescue the span into a real company name.
    return True


def _tidy_company(candidate: str) -> str | None:
    """Trim a raw 'before the verb' span down to a plausible company name."""
    if not candidate:
        return None
    name = candidate.strip(" \t\r\n-–—:|,.\"'“”‘’()[]")
    if not name:
        return None
    # Drop a trailing connector that sometimes precedes the verb
    # (e.g. "Acme, which" -> handled here defensively).
    name = re.sub(r"\b(which|that|who|reportedly|now|has|have|just)\s*$", "", name,
                  flags=re.IGNORECASE).strip(" ,")
    if not name:
        return None
    words = name.split()
    # Cap absurdly long spans (a sentence, not a company) to the last few words,
    # which are usually the proper noun closest to the verb.
    if len(words) > 6:
        name = " ".join(words[-6:])
        words = name.split()
    # Single lowercase stopword -> not a real entity.
    if len(words) == 1 and words[0].lower() in _STOPWORDS:
        return None
    # Must contain at least one capitalized or all-caps token to look like a
    # proper noun (avoids "the firm", "a startup" leaking through).
    if not any(w[:1].isupper() or w.isupper() for w in words):
        return None
    # Reject generic/collective categories ("Saudi startups", "GCC developers"):
    # these name a market segment, not a company. Never fabricate.
    if _is_collective_plural(words):
        return None
    return name


def extract_company(title: str, summary: str | None = None) -> str | None:
    """Heuristically pull the company that raised from a funding headline.

    Strategy: find a funding verb (raises/secures/closes/lands/bags/...) and take
    the proper-noun span immediately before it. Falls back to the summary if the
    title yields nothing. Returns None (never a fabricated name) on failure.
    """
    for text in (title, summary):
        cleaned = _clean_title(text or "")
        if not cleaned:
            continue
        m = _VERB_PATTERN.search(cleaned)
        if not m:
            continue
        before = cleaned[: m.start()]
        # Strip a leading subordinate clause ("As Saudi proptech booms, Acme
        # raises ..." -> "Acme") so only the head noun phrase becomes the company.
        before = _strip_leading_clause(before)
        # If the token right before the verb is a connector ("...that raised"),
        # this is not a "<Company> raised" structure -> do not fabricate.
        pre_words = re.findall(r"[A-Za-z][\w&'.-]*", before)
        if pre_words and pre_words[-1].lower() in _PRE_VERB_BLOCKERS:
            continue
        company = _tidy_company(before)
        if company:
            return company
    return None


def _first_match(text: str, needles) -> str | None:
    low = (text or "").lower()
    for n in needles or []:
        if n and n.lower() in low:
            return n
    return None


def _extract_date(title: str, summary: str | None) -> str | None:
    for text in (summary, title):
        if not text:
            continue
        m = _DATE_RE.search(text)
        if m:
            iso = parse_date(m.group(1))
            if iso:
                return iso
    return None


def _build_queries(icp: dict, *, max_queries: int = 8) -> list[str]:
    """Combine ICP fields with funding terms into a small, deduped query set."""
    industries = icp.get("industries") or []
    geos = icp.get("geos") or []
    keywords = icp.get("keywords") or []
    seeds = icp.get("seed_companies") or []
    competitors = icp.get("competitors") or []

    queries: list[str] = []

    # Named companies (seeds/competitors) get a precise "<name> raises funding".
    for name in list(seeds) + list(competitors):
        if name:
            queries.append(f'"{name}" funding raises')

    # Industry x funding term, optionally pinned to the first geo for locality.
    geo = geos[0] if geos else None
    bases = list(industries) + list(keywords)
    if not bases:
        bases = [None]  # still emit generic funding queries if ICP is thin
    for base in bases:
        for term in _FUNDING_TERMS:
            parts = [p for p in (base, term, geo) if p]
            if parts:
                queries.append(" ".join(parts))

    # Dedup case-insensitively, preserve order, cap the total.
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


def _llm_extract_company(title: str, summary: str | None) -> str | None:
    """Optional LLM refinement (env-gated; default path stays heuristic/offline)."""
    if not (config.have_llm() and os.environ.get("PROSPECTOR_LLM_EXTRACT") == "1"):
        return None
    try:
        from .. import llm
        data = llm.json_complete(
            "Extract the single company that RAISED money from this funding "
            "headline. Respond as JSON {\"company\": <name or null>}. Headline: "
            f"{title!r}. Context: {(summary or '')[:300]!r}.",
            system="You extract the funded company name. If unsure, use null. Never invent a name.",
        )
        if isinstance(data, dict):
            name = data.get("company")
            if isinstance(name, str) and name.strip():
                return name.strip()
    except Exception as e:  # noqa: BLE001
        log.debug("llm funding extract failed: %s", type(e).__name__)
    return None


class FundingDetector:
    """Detects funding-round signals from free SearXNG discovery."""

    name = "funding"
    kind = "funding"

    def detect(
        self,
        icp: dict,
        *,
        search_fn: Callable[..., Any],
        fetch_fn: Callable[..., Any] | None = None,
        limit: int = 20,
    ) -> list[Signal]:
        icp = icp or {}
        queries = _build_queries(icp)
        per_query = max(1, limit // max(1, len(queries))) if queries else limit
        # Give each query enough headroom to surface a few hits.
        per_query = max(per_query, 5)

        industries = icp.get("industries") or []
        geos = icp.get("geos") or []

        # 1) Collect every raw result across queries into one list, deduped by url,
        #    respecting the monthly freshness window. Exception-soft per query.
        raw: list[dict] = []
        seen_urls: set[str] = set()
        for query in queries:
            try:
                results = search_fn(
                    query, limit=per_query, time_range="month", language="en"
                ) or []
            except Exception as e:  # noqa: BLE001
                log.warning("funding search failed for %r: %s", query[:60], type(e).__name__)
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

        # 2) LLM-first extraction (ICP-relevance filtered), regex heuristic as the
        #    offline fallback. smart_extract never raises (it swallows LLM errors).
        try:
            entities = extract.smart_extract(
                raw, kind=self.kind, icp=icp, heuristic=self._heuristic
            )
        except Exception as e:  # noqa: BLE001
            log.warning("funding smart_extract failed: %s", type(e).__name__)
            entities = []

        # 3) One Signal per clean entity, deduped by (company.lower(), url).
        signals: list[Signal] = []
        seen: set[tuple[str, str]] = set()  # (company_name.lower(), url)
        for ent in entities:
            company = (ent.get("company") or "").strip()
            url = (ent.get("url") or "").strip()
            if not company:
                continue
            dedup_key = (company.lower(), url)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            title = ent.get("title")
            summary = ent.get("summary")
            blob = f"{title or ''} {summary or ''}"
            signals.append(Signal(
                kind="funding",
                title=title,
                summary=summary,
                url=url or None,
                source="searxng:funding",
                signal_date=base.parse_date(ent.get("date")),
                company_name=company,
                company_extra={
                    "industry": _first_match(blob, industries),
                    "hq_geo": _first_match(blob, geos),
                },
            ))
            if len(signals) >= limit:
                break
        return signals

    @staticmethod
    def _heuristic(result: dict) -> dict | None:
        """Per-result regex adapter (the offline fallback for smart_extract).

        Wraps the existing ``extract_company`` heuristic into the shape
        ``{company, person?, person_title?, summary?, date?}`` or None when no
        real company is the subject. Never fabricates.
        """
        if not isinstance(result, dict):
            return None
        title = (result.get("title") or "").strip()
        summary = (result.get("description") or "").strip()
        company = extract_company(title, summary)
        if not company:
            return None
        return {
            "company": company,
            "summary": summary or None,
            "date": _extract_date(title, summary),
        }


detector = FundingDetector()
