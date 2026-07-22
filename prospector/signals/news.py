"""Generic company news + expansion/launch/partnership detector.

This is the broadest, weakest-intent detector in the fleet. Where the funding /
leadership / job-change detectors chase strong "money + people moving" signals,
``news`` casts a wide net over press headlines: a company opening a new office,
launching a product, announcing a partnership, or simply being in the news. The
intent is weaker, so the base strength is low (``KIND_STRENGTH["news"] == 0.45``,
``"expansion" == 0.80``), but the coverage is broad and free.

Free-first: it only uses the injected ``search_fn`` (SearXNG). It does NOT call an
LLM (company extraction is a cheap heuristic on the headline), so it runs fully
offline in tests. It never fabricates: when a company name cannot be pulled out of
a headline the result is skipped rather than invented.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from . import base, extract
from .base import Signal, parse_date

# --- search vocabulary ------------------------------------------------------
# Terms appended to ICP context to surface generic + expansion news. Order is
# rough priority; we cap the final query list at MAX_QUERIES.
_NEWS_TERMS = [
    "launches",
    "opens new office",
    "expands",
    "expansion",
    "announces",
    "new project",
    "partnership",
    "signs agreement",
]

MAX_QUERIES = 8

# --- classification vocabulary ----------------------------------------------
# A headline+summary counts as "expansion" (stronger) if it mentions any of the
# spec expansion terms: launch, launches, opens, opening, new office, new market,
# expand, expansion, new project, partnership, signs agreement.
_EXPANSION_RE = re.compile(
    r"\b("
    r"expand(?:s|ed|ing)?|expansion|"
    r"launch(?:es|ed|ing)?|"
    r"open(?:s|ed|ing)?|"
    r"new\s+office|new\s+market|new\s+project|"
    r"partnership|"
    r"signs?\s+agreement"
    r")\b",
    re.IGNORECASE,
)

# Verbs/phrases that typically follow a company name in a headline. The token(s)
# *before* the first such verb are our best guess at the company entity.
_COMPANY_VERBS = [
    "launches",
    "launched",
    "launch",
    "opens",
    "opened",
    "expands",
    "expanded",
    "announces",
    "announced",
    "unveils",
    "unveiled",
    "signs",
    "signed",
    "partners",
    "partnered",
    "acquires",
    "acquired",
    "raises",
    "secures",
    "enters",
    "to launch",
    "to open",
    "to expand",
    "plans to",
    "introduces",
    "introduced",
]
_COMPANY_VERBS_RE = re.compile(
    r"\b(" + "|".join(re.escape(v) for v in sorted(_COMPANY_VERBS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# Lowercase leading words that are never a company name (publisher prefixes etc).
_STOPWORD_HEADS = {
    "the", "a", "an", "this", "that", "these", "those", "how", "why", "what",
    "when", "where", "who", "top", "best", "new", "breaking", "report", "video",
    "watch", "exclusive", "opinion", "analysis", "update", "live", "just", "in",
    "as", "after", "before", "amid", "with", "from", "is", "are", "was", "were",
}

# Trailing connective words we trim off a captured entity span.
_TRAILING_NOISE = {"to", "and", "of", "for", "in", "on", "the", "a", "an", "&", "-", "with"}

# Relative pronouns that introduce a clause tail. "5 developers that watch" puts
# "that" at the end of the captured span; we trim the relative-clause tail so the
# leftover ("5 developers") can be judged on its own merits (and rejected below).
_RELATIVE_TAILS = {"that", "which", "who", "whom", "whose", "where", "when"}

# Generic/collective plurals. A listicle headline ("5 Saudi developers ...",
# "Top firms launch ...") names a category, not a company. If the captured span
# is only adjectives/geos plus one of these, with no real proper noun, we reject
# rather than fabricate a company called "Saudi developers".
_COLLECTIVE_PLURALS = {
    "startups", "companies", "firms", "developers", "investors", "founders",
    "businesses", "brands", "players", "lenders", "banks", "funds",
    "enterprises", "ventures", "operators", "providers", "vendors", "makers",
    "leaders", "names", "stocks", "picks",
}


def _clean_token(tok: str) -> str:
    return tok.strip().strip(",.:;\"'()[]")


def _is_collective_span(tokens: list[str]) -> bool:
    """True if the span is a generic category ("Saudi developers") not a company.

    The head noun (last token) is a collective plural and no token is a real
    proper noun (every other token is a stopword or a plain adjective/geo, never
    an all-caps acronym brand). We never fabricate a company from a category.
    """
    if not tokens:
        return False
    head = tokens[-1].lower().strip(".,")
    if head not in _COLLECTIVE_PLURALS:
        return False
    for tok in tokens[:-1]:
        if tok.isupper() and len(tok) >= 2:
            return False  # an acronym brand token -> a real company, keep it
    return True


def extract_company_news(title: str | None, summary: str | None = None) -> str | None:
    """Best-effort company name = the entity span before the action verb.

    Heuristic, never fabricated: if no plausible company-looking span is found we
    return ``None`` so the caller skips the headline. We look at the title first,
    then fall back to the summary.

    Examples
    --------
    "Acme Robotics launches new warehouse in Riyadh" -> "Acme Robotics"
    "Saudi Telecom Company announces partnership"     -> "Saudi Telecom Company"
    "How to win at sales in 2026"                     -> None  (no entity verb)
    """
    for text in (title, summary):
        name = _extract_from_text(text)
        if name:
            return name
    return None


def _extract_from_text(text: str | None) -> str | None:
    if not text:
        return None
    text = text.strip()
    m = _COMPANY_VERBS_RE.search(text)
    if not m:
        return None
    span = text[: m.start()].strip()
    if not span:
        return None

    tokens = [_clean_token(t) for t in span.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return None

    # Drop a publisher prefix like "Breaking:" or a leading stopword head.
    while tokens and tokens[0].lower() in _STOPWORD_HEADS:
        tokens.pop(0)
    # Trim a trailing relative-clause tail ("5 developers that", "firms which")
    # so the leftover noun phrase is judged on its own (and rejected if generic).
    while tokens and tokens[-1].lower() in _RELATIVE_TAILS:
        tokens.pop()
    # Trim trailing connectives ("X and", "X to").
    while tokens and tokens[-1].lower() in _TRAILING_NOISE:
        tokens.pop()
    if not tokens:
        return None

    # Reject listicle/collective headlines that start with a bare number
    # ("5 Saudi developers ...", "7 firms ..."). A purely numeric leading token
    # is a counter, not a company. "3M" (digit+letter, one token) is fine.
    if tokens[0].isdigit():
        return None

    # A real company entity should start with a capital / digit (proper noun).
    # Pure lowercase leftovers are almost certainly a generic phrase, not a name.
    if not (tokens[0][0].isupper() or tokens[0][0].isdigit()):
        return None

    # Reject a generic/collective category ("Saudi developers", "Top firms"):
    # it names a market segment, not a company. Never fabricate.
    if _is_collective_span(tokens):
        return None

    # Keep entities short (company names are usually 1 to ~5 words). A very long
    # span before the verb is probably a sentence, not a name -> reject.
    if len(tokens) > 6:
        return None

    name = " ".join(tokens)
    # Require at least one alphabetic character (avoid pure punctuation/numbers).
    if not any(c.isalpha() for c in name):
        return None
    return name


def _is_expansion(title: str | None, summary: str | None) -> bool:
    blob = " ".join(x for x in (title, summary) if x)
    return bool(_EXPANSION_RE.search(blob))


def _find_geo(text: str, geos: list[str]) -> str | None:
    low = (text or "").lower()
    for g in geos or []:
        if g and g.lower() in low:
            return g
    return None


def _build_queries(icp: dict) -> list[str]:
    """Combine ICP industries/geos/keywords with the news terms (<= MAX_QUERIES)."""
    industries = [i for i in (icp.get("industries") or []) if i]
    geos = [g for g in (icp.get("geos") or []) if g]
    keywords = [k for k in (icp.get("keywords") or []) if k]

    # Context anchors: prefer industry, then keyword, then geo. We want each
    # query to be specific enough to return company news, not random articles.
    anchors: list[str] = []
    anchors.extend(industries)
    anchors.extend(keywords)
    if not anchors:
        # No firmographic anchor at all: lean on geo so queries stay scoped.
        anchors.extend(geos)
    if not anchors:
        anchors = [""]  # truly empty ICP -> bare news-term queries

    geo_suffix = f" {geos[0]}" if geos else ""

    queries: list[str] = []
    seen: set[str] = set()
    # Pair anchors with news terms round-robin so we get variety within the cap.
    for term in _NEWS_TERMS:
        for anchor in anchors:
            q = " ".join(p for p in (anchor.strip(), term) if p).strip()
            if geo_suffix and geo_suffix.strip().lower() not in q.lower():
                q = f"{q}{geo_suffix}"
            q = q.strip()
            if not q or q.lower() in seen:
                continue
            seen.add(q.lower())
            queries.append(q)
            if len(queries) >= MAX_QUERIES:
                return queries
    return queries[:MAX_QUERIES]


class NewsDetector:
    """Broad, weak-intent company news + expansion detector."""

    name = "news"
    kind = "news"

    def detect(
        self,
        icp: dict,
        *,
        search_fn: Callable[..., Any],
        fetch_fn: Callable[..., Any] | None = None,
        limit: int = 20,
    ) -> list[Signal]:
        icp = icp or {}
        geos = [g for g in (icp.get("geos") or []) if g]
        language = (icp.get("languages") or ["en"])[0]

        queries = _build_queries(icp)
        if not queries:
            return []

        per_query = max(1, limit // len(queries)) if queries else limit

        # 1) Collect all raw results across queries, dedup by url, respect limit.
        raw: list[dict] = []
        seen_urls: set[str] = set()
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
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                raw.append(r)
                if len(raw) >= limit:
                    break
            if len(raw) >= limit:
                break

        if not raw:
            return []

        # 2) LLM-first extraction (ICP-relevance filtered), regex heuristic as the
        #    offline fallback. Exception-soft: smart_extract never raises here.
        def _heuristic(r: dict) -> dict | None:
            title = (r.get("title") or "").strip() or None
            summary = (r.get("description") or "").strip() or None
            company = extract_company_news(title, summary)
            if not company:
                return None  # never fabricate a company name
            date = parse_date(
                r.get("published") or r.get("date") or r.get("publishedDate")
            )
            return {"company": company, "date": date, "summary": summary}

        try:
            entities = extract.smart_extract(
                raw, kind=self.kind, icp=icp, heuristic=_heuristic
            )
        except Exception:  # noqa: BLE001 - never let extraction kill the run
            entities = []

        # 3) Build one Signal per clean entity, deduped by (company.lower(), url).
        signals: list[Signal] = []
        seen_sig: set[tuple[str, str]] = set()
        for ent in entities:
            company = (ent.get("company") or "").strip()
            if not company:
                continue
            url = ent.get("url")
            key = (company.lower(), url or "")
            if key in seen_sig:
                continue
            seen_sig.add(key)

            title = ent.get("title")
            summary = ent.get("summary")
            kind = "expansion" if _is_expansion(title, summary) else "news"
            hq_geo = _find_geo(" ".join(x for x in (title, summary) if x), geos)

            signals.append(
                Signal(
                    kind=kind,
                    title=title,
                    summary=summary,
                    url=url,
                    source="searxng:news",
                    signal_date=base.parse_date(ent.get("date")),
                    company_name=company,
                    company_extra={"hq_geo": hq_geo},
                )
            )
            if len(signals) >= limit:
                break
        return signals


# Module-level detector instance (the registry imports this).
detector = NewsDetector()
