"""Hiring signal detector.

A company hiring for roles implied by the ICP is *growing and has budget* — a
classic buying-intent signal. We discover fresh hiring posts via the free
``search_fn`` (SearXNG), then extract the company and (when present) the role
from each result's title/snippet.

Free-first and never-fabricate:
- Discovery uses only the injected ``search_fn``; no paid APIs.
- Extraction is rule-based (regex) first. The LLM (DeepSeek via ``prospector.llm``)
  is only a guarded fallback when the rules can't find a company, and it is
  skipped entirely when no API key is configured so offline tests pass with no
  network.
- If no company can be resolved, the result is skipped (no invented names).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from .. import config, llm
from . import base, extract
from .base import Signal

log = logging.getLogger("prospector.signals.hiring")

# Phrases that mark a hiring post. Used both to build queries and to locate the
# company/role inside the title or snippet.
HIRING_PHRASES = [
    "is hiring",
    "we're hiring",
    "we are hiring",
    "now hiring",
    "job opening",
    "job vacancy",
    "careers",
    "we're looking for",
    "we are looking for",
    "join our team",
]

# Connector words that introduce a role after the hiring phrase, e.g.
# "is hiring a Head of Sales", "now hiring an Account Executive".
_ROLE_LEAD = r"(?:a|an|our|for|its|their|the)\s+"

# Tokens that should never be treated as a company name on their own (they are
# generic page/section words, not entities).
_BAD_COMPANY = {
    "", "we", "we're", "we are", "they", "the", "a", "an", "job", "jobs",
    "careers", "career", "hiring", "now", "join", "our", "team", "linkedin",
    "company", "page", "home", "about",
}

# Phrases that introduce a role even without a hiring verb (for snippet mining).
_ROLE_HINT = re.compile(
    r"\b(?:hiring|seeking|looking for|recruiting|opening for)\s+" + _ROLE_LEAD + r"?([A-Z][\w/&,\- ]{2,60})",
    re.IGNORECASE,
)


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def _trim_role(role: str | None) -> str | None:
    if not role:
        return None
    role = _clean(role)
    # Cut at common boundaries (location / sentence enders) to keep the role tight.
    role = re.split(r"\b(?:in|at|based|located|to join|remote|position)\b", role, maxsplit=1, flags=re.IGNORECASE)[0]
    role = role.strip(" .,-|:;")
    # Drop a trailing dangling article.
    role = re.sub(r"\s+(?:a|an|the)$", "", role, flags=re.IGNORECASE).strip()
    if len(role) < 2 or len(role) > 80:
        return None
    return role or None


def _valid_company(name: str | None) -> str | None:
    if not name:
        return None
    name = _clean(name).strip(" .,-|:;\"'")
    # Strip a leading article.
    name = re.sub(r"^(?:the|a|an)\s+", "", name, flags=re.IGNORECASE).strip()
    if not name or name.lower() in _BAD_COMPANY:
        return None
    # A plausible company is 1..6 words, not a whole sentence.
    if len(name) > 60 or len(name.split()) > 6:
        return None
    # Must contain a letter.
    if not re.search(r"[A-Za-z؀-ۿ]", name):
        return None
    return name


def _extract_role_after_phrase(text: str, phrase: str) -> str | None:
    """Find a role mentioned right after a hiring phrase within ``text``.

    The role capture stops at a sentence boundary (period) so a snippet that
    continues past the role ("...Account Executive. Join our team") does not
    leak the following sentence into the role.
    """
    pat = re.compile(re.escape(phrase) + r"\s+" + _ROLE_LEAD + r"?([A-Z][\w/&,\- ]{2,70})", re.IGNORECASE)
    m = pat.search(text)
    if m:
        return _trim_role(m.group(1))
    return None


def extract_hiring(title: str | None, summary: str | None) -> dict | None:
    """Rule-based extraction of {company, role} from a hiring post.

    Returns None when no company can be confidently identified (never fabricate).
    The role is optional (may be None) but the company is required.
    """
    title = _clean(title)
    summary = _clean(summary)
    blob = f"{title}. {summary}".strip()
    if not blob:
        return None

    company: str | None = None
    role: str | None = None

    # 1) "<Company> is hiring ..." / "<Company> is now hiring ..." -> entity
    #    before the hiring verb. Prefer the title, fall back to the snippet.
    for src in (title, summary):
        if company:
            break
        m = re.search(
            r"^(.{2,60}?)\s+(?:is|are)\s+(?:now\s+|currently\s+)?hiring\b",
            src,
            re.IGNORECASE,
        )
        if m:
            company = _valid_company(m.group(1))

    # 2) "careers at <Company>" / "jobs at <Company>" / "join <Company>"
    if not company:
        m = re.search(
            r"\b(?:careers?|jobs?|opportunities|work)\s+at\s+([A-Z][\w&,'\- ]{1,50})",
            blob,
            re.IGNORECASE,
        )
        if m:
            company = _valid_company(m.group(1))
    if not company:
        m = re.search(r"\bjoin\s+([A-Z][\w&,'\- ]{1,50}?)(?:'s)?\b", blob)
        if m:
            company = _valid_company(m.group(1))

    # 3) "<Company> careers" / "<Company> jobs" (entity before the keyword).
    if not company:
        m = re.search(r"^(.{2,50}?)\s+(?:careers?|jobs?|is now hiring)\b", title, re.IGNORECASE)
        if m:
            company = _valid_company(m.group(1))

    if not company:
        return None

    # --- Role extraction (optional) -----------------------------------------
    for phrase in ("hiring", "now hiring", "is hiring", "looking for", "seeking"):
        role = _extract_role_after_phrase(blob, phrase)
        if role:
            break
    if not role:
        m = _ROLE_HINT.search(blob)
        if m:
            role = _trim_role(m.group(1))

    return {"company": company, "role": role}


def _extract_with_llm(title: str, summary: str) -> dict | None:
    """Guarded LLM fallback. Returns {company, role} or None. Never raises."""
    if not config.have_llm():
        return None
    prompt = (
        "Extract the hiring company and the open role from this job/hiring post. "
        "Return JSON {\"company\": str|null, \"role\": str|null}. "
        "company = the organization that is hiring (not a job board, not a city). "
        "role = the job title being hired, or null if not stated. "
        "Do not invent anything; use null when unknown.\n\n"
        f"TITLE: {title}\nSNIPPET: {summary}"
    )
    try:
        data = llm.json_complete(prompt, temperature=0.0, max_tokens=200)
    except Exception as e:  # noqa: BLE001
        log.debug("hiring llm extract failed: %s", type(e).__name__)
        return None
    if not isinstance(data, dict):
        return None
    company = _valid_company(data.get("company"))
    if not company:
        return None
    return {"company": company, "role": _trim_role(data.get("role"))}


class HiringDetector:
    name = "hiring"
    kind = "hiring"

    def _queries(self, icp: dict) -> list[str]:
        """Up to 8 queries combining ICP facets with hiring phrases."""
        industries = [t for t in (icp.get("industries") or []) if t]
        geos = [g for g in (icp.get("geos") or []) if g]
        keywords = [k for k in (icp.get("keywords") or []) if k]
        titles = [t for t in (icp.get("titles") or []) if t]

        # Topical seeds: prefer industries, then keywords, then target titles.
        seeds = industries[:3] or keywords[:3] or titles[:2] or ["companies"]
        geo = geos[0] if geos else ""

        queries: list[str] = []

        def add(q: str) -> None:
            q = _clean(q)
            if q and q not in queries and len(queries) < 8:
                queries.append(q)

        for seed in seeds:
            base = f"{seed} {geo}".strip()
            add(f'{base} "is hiring"')
            add(f'{base} "now hiring"')
        # A couple of broader phrasings + the LinkedIn jobs vertical.
        if seeds:
            top = f"{seeds[0]} {geo}".strip()
            add(f'{top} "we\'re hiring" job opening')
            add(f'{top} careers site:linkedin.com/jobs')
        return queries[:8]

    def _heuristic(self, result: dict) -> dict | None:
        """Per-result regex adapter for ``extract.smart_extract``.

        Wraps the offline rule-based ``extract_hiring`` into the shape the shared
        extractor expects: ``{"company", "summary": "Hiring for <role>"}`` or
        ``None`` when no company can be resolved (never fabricate). The role is
        folded into the summary because the hiring "event" is the open role.
        """
        if not isinstance(result, dict):
            return None
        title = result.get("title") or ""
        summary = result.get("description") or result.get("snippet") or ""
        info = extract_hiring(title, summary)
        if not info:
            info = _extract_with_llm(_clean(title), _clean(summary))
        if not info or not info.get("company"):
            return None
        role = info.get("role")
        out: dict[str, Any] = {"company": info["company"]}
        if role:
            out["summary"] = f"Hiring for {role}"
        return out

    def detect(
        self,
        icp: dict,
        *,
        search_fn: Callable[..., Any],
        fetch_fn: Callable[..., Any] | None = None,
        limit: int = 20,
    ) -> list[Signal]:
        # 1) Collect raw results across all queries, deduped by url, capped at limit.
        per_query = max(3, limit // 4)
        raw: list[dict] = []
        seen_urls: set[str] = set()
        for query in self._queries(icp):
            try:
                results = search_fn(query, limit=per_query, time_range="month") or []
            except Exception as e:  # noqa: BLE001
                log.warning("hiring search failed for %r: %s", query[:50], type(e).__name__)
                continue
            for r in results:
                if not isinstance(r, dict):
                    continue
                url = (r.get("url") or "").strip()
                # Dedup raw results by url (keep the first); urlless results pass through.
                if url:
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)
                raw.append(r)
            if len(raw) >= limit:
                raw = raw[:limit]
                break

        # 2) LLM-first extraction (ICP-relevance filtered), regex as offline fallback.
        try:
            entities = extract.smart_extract(
                raw, kind=self.kind, icp=icp, heuristic=self._heuristic
            )
        except Exception as e:  # noqa: BLE001
            log.warning("hiring smart_extract failed: %s", type(e).__name__)
            entities = []

        # 3) Build one Signal per clean entity, deduped on (company_lower, url).
        signals: list[Signal] = []
        seen: set[tuple[str, str]] = set()  # dedup on (company_lower, url)
        for ent in entities:
            if len(signals) >= limit:
                break
            company = (ent.get("company") or "").strip()
            if not company:
                continue
            url = (ent.get("url") or "").strip() or None
            key = (company.lower(), url or "")
            if key in seen:
                continue
            seen.add(key)

            signals.append(
                Signal(
                    kind="hiring",
                    title=ent.get("title"),
                    summary=ent.get("summary"),
                    url=url,
                    source="searxng:hiring",
                    signal_date=base.parse_date(ent.get("date")),
                    company_name=company,
                    company_extra={k: v for k, v in (
                        ("industry", (icp.get("industries") or [None])[0]),
                        ("hq_geo", (icp.get("geos") or [None])[0]),
                    ) if v},
                    raw={"title": ent.get("title"), "person": ent.get("person"),
                         "person_title": ent.get("person_title")},
                )
            )

        return signals


detector = HiringDetector()
