"""Job-change / leadership-change detector.

A *new budget owner just arrived*: someone was appointed, promoted, named, or
joined a company in a target role. That person is a fresh, warm point of entry
because new leaders re-evaluate vendors and tools in their first weeks.

Free-first: we query SearXNG (the injected ``search_fn``) for recent
appointment headlines combining ICP titles/industries/geos with appointment
phrases, then parse person + new title + company out of the result text with
cheap regex heuristics. We NEVER fabricate: if we cannot pull a company name we
skip the result rather than invent one.

Classification:
- ``leadership_change`` when the new title looks C-suite (ceo/cfo/.../founder/
  president/managing director ...), the strongest "money + people moving" tier.
- ``job_change`` otherwise (still a new role, still a fresh budget owner).
"""

from __future__ import annotations

import re
from typing import Any, Callable

from . import base, extract
from .base import Signal, parse_date

# --------------------------------------------------------------------------
# Query building
# --------------------------------------------------------------------------
# Appointment phrases, ordered roughly by signal strength.
_APPOINT_PHRASES = (
    '"appointed"',
    '"joins as"',
    '"named"',
    '"promoted to"',
    '"new CEO"',
    '"starts new position"',
    '"appointed as"',
)

_MAX_QUERIES = 8


def _icp_focus(icp: dict) -> str:
    """One short phrase combining the most distinctive ICP facet.

    We bias toward titles, then industries, then geos so the query stays tight
    enough that SearXNG returns appointment news rather than generic noise.
    """
    titles = icp.get("titles") or []
    industries = icp.get("industries") or []
    geos = icp.get("geos") or []
    parts: list[str] = []
    if titles:
        parts.append(titles[0])
    if industries:
        parts.append(industries[0])
    if geos:
        parts.append(geos[0])
    return " ".join(str(p) for p in parts if p).strip()


def build_queries(icp: dict) -> list[str]:
    """Up to 8 appointment-news queries scoped to the ICP, plus a LinkedIn lane."""
    focus = _icp_focus(icp)
    queries: list[str] = []
    for phrase in _APPOINT_PHRASES:
        q = f"{focus} {phrase}".strip() if focus else phrase
        queries.append(q)
        if len(queries) >= _MAX_QUERIES - 1:
            break
    # One LinkedIn-profile lane to surface the new role directly on the person.
    li_focus = focus or (icp.get("titles") or icp.get("industries") or [""])[0]
    queries.append(f"{li_focus} appointed site:linkedin.com/in".strip())
    return queries[:_MAX_QUERIES]


# --------------------------------------------------------------------------
# Parsing: <Person> <action> <Title> at <Company>
# --------------------------------------------------------------------------
# A person/company token: starts with a capital letter, allows internal spaces,
# dots, hyphens, ampersands and apostrophes. Kept deliberately conservative so
# we do not grab whole sentences.
_NAME = r"[A-Z][A-Za-z.'-]+(?:\s+[A-Z][A-Za-z.'&-]+){0,4}"
_TITLE = r"[A-Za-z][\w&/.,'\- ]{2,80}"

# Leading filler words that sometimes prefix a company name ("at the Acme Corp").
_COMPANY = r"(?:the\s+)?[A-Z][\w.'&-]+(?:\s+[A-Z0-9][\w.'&-]+){0,5}"

# Order matters: more specific patterns first.
_PATTERNS = (
    # "Acme Corp names Jane Doe as Chief Marketing Officer"
    re.compile(
        rf"(?P<company>{_COMPANY})\s+(?:names|appoints|hires|welcomes)\s+"
        rf"(?P<person>{_NAME})\s+as\s+(?:its\s+|the\s+|new\s+)*(?P<title>{_TITLE})",
    ),
    # "Jane Doe joins Acme Corp as Chief Marketing Officer"
    re.compile(
        rf"(?P<person>{_NAME})\s+joins\s+(?P<company>{_COMPANY})\s+as\s+"
        rf"(?:its\s+|the\s+|new\s+)*(?P<title>{_TITLE})",
    ),
    # "Jane Doe appointed/named as Chief Marketing Officer at Acme Corp"
    re.compile(
        rf"(?P<person>{_NAME})\s+(?:appointed|named|promoted)\s+"
        rf"(?:to\s+|as\s+|the\s+role\s+of\s+)?(?:its\s+|the\s+|new\s+)*"
        rf"(?P<title>{_TITLE})\s+(?:at|of|for)\s+(?P<company>{_COMPANY})",
    ),
    # "Jane Doe named Chief Marketing Officer of Acme Corp" (no connector verb)
    re.compile(
        rf"(?P<person>{_NAME})\s+(?:is\s+)?(?:the\s+)?new\s+"
        rf"(?P<title>{_TITLE})\s+(?:at|of|for)\s+(?P<company>{_COMPANY})",
    ),
)

# Words that, if they are the whole "company", mean we actually failed to parse
# a real company and should skip (never fabricate / never use filler).
_BAD_COMPANY = {
    "the", "a", "an", "new", "its", "his", "her", "their", "ceo", "cfo", "coo",
    "cto", "cmo", "company", "chief", "officer", "president", "director",
    "leadership", "board", "team", "role", "position", "as", "at", "of",
}

# Trailing fragments to trim off a captured title. We deliberately do NOT trim
# "of/for/to" because real titles contain them ("Head of Sales", "VP of Growth").
_TITLE_TRIM = re.compile(r"\s+(?:at|in|amid|after|as|and|to lead|to head)\b.*$", re.IGNORECASE)


# A real, fully-qualified date in free text. We only ever feed a span that
# matches one of these to ``parse_date`` -- never raw free text, because
# dateutil's fuzzy parser turns a bare year ("...in 2026") into 2026-01-01,
# fabricating a day/month we never observed.
_MONTH = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t)?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)"
)
_REAL_DATE_RE = re.compile(
    r"(?:"
    r"\b\d{4}-\d{2}-\d{2}\b"                                   # ISO 2026-05-12
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"                            # 12/05/2026
    r"|\b\d{1,2}\s+" + _MONTH + r"\.?\s+\d{4}\b"               # 12 May 2026
    r"|\b" + _MONTH + r"\.?\s+\d{1,2},?\s+\d{4}\b"             # May 12, 2026
    r"|\b" + _MONTH + r"\.?\s+\d{4}\b"                         # May 2026 (month-year)
    r")",
    re.IGNORECASE,
)


def _extract_signal_date(title: str | None, summary: str | None) -> str | None:
    """Return an ISO date ONLY when a real day/month/year pattern is present.

    A bare year ("named CEO in 2026") yields None: we never let dateutil's fuzzy
    parser invent a day and month from a lone year. We check the summary first
    (usually carries the dateline), then the title.
    """
    for text in (summary, title):
        if not text:
            continue
        m = _REAL_DATE_RE.search(text)
        if m:
            iso = parse_date(m.group(0))
            if iso:
                return iso
    return None


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip(" .,:;-–—")


def _looks_like_company(company: str) -> bool:
    c = _clean(company)
    if not c or len(c) < 2:
        return False
    words = [w for w in re.split(r"\s+", c) if w]
    # Every token a stop/role word -> not a real company.
    if all(w.lower().strip(".,") in _BAD_COMPANY for w in words):
        return False
    return True


_SENT_SPLIT = re.compile(r"(?<=[.!?؟])\s+|\s+[-|•]\s+|\s*–\s*|\s*—\s*")


def _segments(title: str | None, summary: str | None) -> list[str]:
    """Clean candidate sentences to match against, title sentences first.

    We never concatenate the title and summary into one string: a greedy
    company capture would otherwise bleed across the boundary and pick up the
    next sentence's leading capitalized word (fabricating a company name).
    """
    segs: list[str] = []
    for src in (title, summary):
        if not src:
            continue
        for piece in _SENT_SPLIT.split(src):
            piece = re.sub(r"\s+", " ", (piece or "")).strip()
            if piece:
                segs.append(piece)
    return segs


def _match_segment(segment: str) -> dict | None:
    for pat in _PATTERNS:
        m = pat.search(segment)
        if not m:
            continue
        company = _clean(m.group("company"))
        if not _looks_like_company(company):
            continue
        person = _clean(m.group("person"))
        new_title = _clean(m.group("title"))
        new_title = _clean(_TITLE_TRIM.sub("", new_title))
        return {
            "person": person or None,
            "title": new_title or None,
            "company": company,
        }
    return None


def parse_appointment(title: str, summary: str | None = None) -> dict | None:
    """Extract {person, title, company} from a headline + summary.

    Returns None when no company can be recovered (we never invent one).
    """
    for segment in _segments(title, summary):
        hit = _match_segment(segment)
        if hit:
            return hit
    return None


def _heuristic(result: dict) -> dict | None:
    """Offline fallback for ``smart_extract``: adapt :func:`parse_appointment`
    into the shared entity shape ``{company, person?, person_title?, summary?,
    date?}|None``. Used only when the LLM is off/unavailable. Never fabricates:
    returns None when no company can be recovered.
    """
    if not isinstance(result, dict):
        return None
    title = (result.get("title") or "").strip()
    summary = (result.get("description") or "").strip()
    parsed = parse_appointment(title, summary)
    if not parsed or not parsed.get("company"):
        return None
    return {
        "company": parsed["company"],
        "person": parsed.get("person"),
        "person_title": parsed.get("title"),
        "summary": summary or None,
        # Only a real date pattern sets the date; a bare year stays None so we
        # never fabricate a day/month via fuzzy parsing.
        "date": _extract_signal_date(title, summary),
    }


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------
_C_SUITE_HINTS = (
    "ceo", "cfo", "coo", "cto", "cmo", "cio", "chief", "founder", "co-founder",
    "president", "managing director", "managing partner",
)


def _seniority_hints(icp: dict) -> tuple[str, ...]:
    extra = []
    for t in (icp.get("titles") or []):
        tl = str(t).lower()
        if any(h in tl for h in _C_SUITE_HINTS):
            extra.append(tl)
    return _C_SUITE_HINTS + tuple(extra)


def classify_kind(new_title: str | None, icp: dict | None = None) -> str:
    """leadership_change if the new title reads C-suite, else job_change."""
    t = (new_title or "").lower()
    if not t:
        return "job_change"
    hints = _seniority_hints(icp or {})
    if any(h in t for h in hints):
        return "leadership_change"
    return "job_change"


def _is_linkedin_profile(url: str | None) -> bool:
    return bool(url) and "linkedin.com/in/" in (url or "").lower()


# --------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------
class JobChangeDetector:
    name = "jobchange"
    kind = "job_change"

    def detect(
        self,
        icp: dict,
        *,
        search_fn: Callable[..., Any],
        fetch_fn: Callable[..., Any] | None = None,
        limit: int = 20,
    ) -> list[Signal]:
        icp = icp or {}
        language = (icp.get("languages") or ["en"])[0]
        queries = build_queries(icp)
        per_query = max(1, limit // max(1, len(queries)))

        # 1+2. Run every query, collect raw results into one list, dedup by url,
        # respect the overall limit. A flaky backend yields [] for that query.
        raw: list[dict] = []
        seen_raw: set[str] = set()
        for q in queries:
            try:
                results = search_fn(
                    q, limit=per_query, time_range="month", language=language
                ) or []
            except Exception:  # noqa: BLE001 - a flaky backend must not kill the run
                results = []
            for r in results:
                if not isinstance(r, dict):
                    continue
                url = (r.get("url") or "").strip()
                if url and url in seen_raw:
                    continue
                if url:
                    seen_raw.add(url)
                raw.append(r)
                if len(raw) >= limit:
                    break
            if len(raw) >= limit:
                break

        # 3. LLM-first clean extraction, regex heuristic as offline fallback.
        try:
            entities = extract.smart_extract(
                raw, kind=self.kind, icp=icp, heuristic=_heuristic
            )
        except Exception:  # noqa: BLE001 - extraction must never crash the run
            entities = []

        # 4. Build one Signal per entity; dedup by (company.lower(), url).
        signals: list[Signal] = []
        seen_sig: set[tuple[str, str]] = set()
        for e in entities:
            company = (e.get("company") or "").strip()
            if not company:
                continue  # never fabricate a company
            url = (e.get("url") or "").strip()
            key = (company.lower(), url)
            if key in seen_sig:
                continue
            seen_sig.add(key)

            person_title = e.get("person_title")
            kind = classify_kind(person_title, icp)
            signals.append(Signal(
                kind=kind,
                title=e.get("title"),
                summary=e.get("summary"),
                url=e.get("url"),
                source="searxng:jobchange",
                signal_date=base.parse_date(e.get("date")),
                company_name=company,
                contact_name=e.get("person"),
                contact_title=person_title,
                contact_linkedin=url if "linkedin.com/in" in url else None,
            ))
            if len(signals) >= limit:
                break
        return signals


detector = JobChangeDetector()
