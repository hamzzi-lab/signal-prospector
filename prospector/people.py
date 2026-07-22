"""People-first prospecting: target a profile, find the matching people.

The company-first path (prospector.enrich) starts from a known company website and
finds its leaders. People-first is the INVERSE and matches how the tool is
described: start from an ICP person-profile (titles + geo + industry), find
PEOPLE on LinkedIn, EXTRACT each one's current company from the snippet, resolve
that company's own website -> domain, guess + MX-validate an email, and create a
scored lead (the contact's title drives the ICP-match, so the person you searched
for is the one that gets scored).

Free-first: discovery + website resolution go through the injected ``search_fn``
(SearXNG). No paid API is ever called and nothing is fabricated: a person with no
extractable current company is skipped, and a company with no resolvable domain
yields email=None / email_status='unknown', never a guessed address.
"""

from __future__ import annotations

import logging
import re

from . import db, enrich, icp as icp_mod, scrape

log = logging.getLogger("prospector.people")

# LinkedIn-result detection + GNews-wrapper unwrapping live in prospector.enrich so
# both the company-first (search_linkedin_leaders) and people-first paths share
# one resilient implementation.
_looks_like_linkedin_profile = enrich.is_linkedin_profile_result
_profile_url = enrich.resolve_profile_url


# ---------------------------------------------------------------------------
# Query building: ICP person-profile -> linkedin.com/in search queries
# ---------------------------------------------------------------------------

def build_people_queries(icp: dict, *, max_queries: int = 3) -> list[str]:
    """Turn an ICP into a small set of ``site:linkedin.com/in`` people queries."""
    icp = icp or {}
    titles = [t.strip() for t in (icp.get("titles") or []) if t and t.strip()][:4]
    geos = [g.strip() for g in (icp.get("geos") or []) if g and g.strip()]
    industries = [i.strip() for i in (icp.get("industries") or []) if i and i.strip()]
    keywords = [k.strip() for k in (icp.get("keywords") or []) if k and k.strip()]

    geo = geos[0] if geos else ""
    context = (industries[:1] or keywords[:1])
    context = context[0] if context else ""
    site = "site:linkedin.com/in"

    queries: list[str] = []
    if titles:
        title_clause = " OR ".join(f'"{t}"' for t in titles)
        q = f"({title_clause})"
        if context:
            q += f' "{context}"'
        if geo:
            q += f' "{geo}"'
        queries.append(f"{q} {site}")
        # A looser, geo-forward variant widens recall when the strict OR is thin.
        if geo or context:
            loose = " ".join(x for x in (titles[0], context, geo) if x)
            queries.append(f"{loose} {site}")
    else:
        base = " ".join(x for x in (context, geo) if x) or "professional"
        queries.append(f"{base} {site}")

    # de-dup, preserve order
    seen, out = set(), []
    for q in queries:
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out[:max_queries]


# ---------------------------------------------------------------------------
# Company extraction: the new hard part (current employer from a snippet)
# ---------------------------------------------------------------------------

# Current-employer markers: "@ Company", "at Company", and LinkedIn's structured
# "experience: Company" / Arabic "الخبرة: Company". The employer must start with a
# capital so common prose ("at the office") does not match.
_AT_COMPANY_RE = re.compile(
    r"(?:@|\bat\b|\bexperience\b|الخبرة)\s*:?\s+([A-Z][A-Za-z0-9&.\- ]{1,45})"
)

# Tokens that, alone, never identify a real employer (a role/function, not a co).
_PEOPLE_GENERIC = enrich._GENERIC_COMPANY_TOKENS | {
    "marketing", "sales", "operations", "finance", "strategy", "hr",
    "it", "people", "growth", "business", "corporate", "executive",
}


def _shares_word(seg: str, name: str) -> bool:
    a = set(re.findall(r"[a-z]+", (seg or "").lower()))
    b = {w for w in re.findall(r"[a-z]+", (name or "").lower()) if len(w) >= 3}
    return bool(a & b)


def _is_generic_company(c: str) -> bool:
    toks = re.findall(r"[a-z0-9]+", (c or "").lower())
    return bool(toks) and all(t in _PEOPLE_GENERIC for t in toks)


def _clean_company(s: str | None) -> str | None:
    """Normalise a candidate employer string (drop Arabic, the bilingual 'l',
    'LinkedIn', trailing punctuation). Returns None if it is not company-shaped."""
    s = enrich._UNICODE_CTRL_RE.sub("", s or "")
    s = re.sub(r"[^\x00-\x7F]+", " ", s)                 # drop non-latin (Arabic)
    s = re.sub(r"\|?\s*linkedin\s*$", "", s, flags=re.I)
    s = re.sub(r"\s+l\s*$", "", s, flags=re.I)            # bilingual "ROSHN l <ar>"
    s = re.sub(r"\s+", " ", s).strip(" -,.|·•")
    if not (2 <= len(s) <= 60):
        return None
    low = s.lower()
    if "linkedin" in low or "http" in low:
        return None
    return s


def extract_person_company(name: str, title: str, description: str) -> str | None:
    """Best-effort CURRENT employer for a person from their LinkedIn snippet.

    Priority: an explicit "@ / at <Company>" (title then description), else the
    trailing title segment that is not itself a role. Returns None rather than
    guess when no company is present (never fabricate an email domain later).
    """
    for text in (title or "", description or ""):
        for m in _AT_COMPANY_RE.finditer(text):
            frag = re.split(r"[.,;|·•]", m.group(1))[0]
            c = _clean_company(frag)
            if c and not _is_generic_company(c):
                return c

    clean_title = re.sub(r"\s*\|\s*linkedin\s*$", "", title or "", flags=re.I)
    segs = [s.strip() for s in re.split(r"\s+[-–—]\s+", clean_title) if s.strip()]
    if segs and _shares_word(segs[0], name):
        segs = segs[1:]
    for seg in reversed(segs):
        if enrich.TITLE_PATTERN.search(seg):   # a role segment, not the company
            continue
        # A real company name never contains a '|' or '/'; those mark a buzzword
        # list ("Strategic | Innovation") or a role list ("Manager / Leasing"),
        # which must not be taken as the employer.
        if "|" in seg or "/" in seg:
            continue
        c = _clean_company(seg)
        if c and not _is_generic_company(c):
            return c
    return None


def _extract_person_title(name: str, title: str, description: str) -> str | None:
    """The person's role from the snippet (cleaned of any '@ Company' suffix)."""
    clean_title = re.sub(r"\s*\|\s*linkedin\s*$", "", title or "", flags=re.I)
    segs = [s.strip() for s in re.split(r"\s+[-–—]\s+", clean_title) if s.strip()]
    if segs and _shares_word(segs[0], name):
        segs = segs[1:]
    def _clean(t: str) -> str:
        t = enrich._UNICODE_CTRL_RE.sub("", t)          # strip RTL / control marks
        t = re.split(r"\s*[@|·•]\s*", t)[0]
        t = re.sub(r"\s+at\s+.+$", "", t, flags=re.I)
        return re.sub(r"\s+", " ", t).strip(" -,.")[:60]

    for seg in segs:
        if enrich.TITLE_PATTERN.search(seg):
            t = _clean(seg)
            if t:
                return t
    m = enrich.TITLE_PATTERN.search(description or "")
    if m:
        frag = _clean((description[m.start():m.start() + 50]).split("\n")[0])
        if frag:
            return frag
    return None


# ---------------------------------------------------------------------------
# People search: profile -> people {name, title, company_name, linkedin_url}
# ---------------------------------------------------------------------------

def search_people(icp: dict, *, search_fn, limit: int = 10) -> list[dict]:
    """Find people matching the ICP profile on LinkedIn, with their company."""
    out: list[dict] = []
    seen: set[str] = set()
    for query in build_people_queries(icp):
        try:
            results = search_fn(query, limit=limit) or []
        except Exception as e:  # noqa: BLE001 - a flaky backend must not kill the run
            log.debug("people search_fn failed for %r: %s", query[:50], type(e).__name__)
            results = []

        for r in results:
            url = r.get("url") or ""
            title_text = r.get("title") or ""
            desc = r.get("description") or ""
            if not _looks_like_linkedin_profile(url, title_text):
                continue

            clean_title = re.sub(r"\s*\|\s*LinkedIn\s*$", "", title_text, flags=re.I)
            segments = re.split(r"\s+[-–—]\s+", clean_title)
            name = enrich._clean_name(segments[0].split("|")[0].strip())
            if name and name == name.lower():
                name = name.title()
            if not enrich._is_valid_name(name):
                continue

            company = extract_person_company(name, title_text, desc)
            if not company:
                continue

            key = name.lower()
            if key in seen:
                continue
            seen.add(key)

            out.append({
                "name": name,
                "title": _extract_person_title(name, title_text, desc),
                "company_name": company,
                "linkedin_url": _profile_url(url),  # resolves a GNews wrapper
                "source": "people_search",
            })

        if out:
            break  # first query that yields people is enough
    return out


# ---------------------------------------------------------------------------
# Company website resolution: name -> own domain (best-effort, free)
# ---------------------------------------------------------------------------

# Two-part SLD labels (e.g. com.sa, co.uk, gov.sa) whose presence means the
# registrable name is the THIRD-from-last label, not the second.
_SLD_LABELS = frozenset({
    "com", "co", "net", "org", "gov", "edu", "ac", "mil", "gob", "go", "or", "ne",
})


def _registrable_label(domain: str) -> str:
    """Best-effort eTLD+1 first label (no public-suffix list): the label just
    before the public suffix. 'kinan.example'->'kinan', 'www.example.com'->'roshn',
    'rafal.re-platform.io'->'re-platform' (so a builder subdomain is excluded)."""
    labels = [p for p in (domain or "").lower().split(".") if p]
    if len(labels) < 2:
        return labels[0] if labels else ""
    if len(labels) >= 3 and labels[-2] in _SLD_LABELS:
        return labels[-3]
    return labels[-2]


def _domain_matches_company(domain: str, company_name: str) -> bool:
    """True if a domain plausibly belongs to the company (shares a name token).

    A company's own site carries a distinctive token of its name in the
    REGISTRABLE label (kinan.example -> 'kinan', example.com -> 'roshn'). Matching
    only the registrable label (not any subdomain) rejects a website-builder /
    SaaS host that merely carries the name as a subdomain (rafal.re-platform.io
    is NOT RAFAL's mail domain) and a wrapper that resolved to an unrelated
    article's domain, at the cost of the rare rebrand/acronym domain -- a
    deliberate precision-over-recall choice so the email waterfall never targets
    the wrong company."""
    label = _registrable_label(domain).replace("-", "")
    tokens = enrich._distinctive_company_tokens(company_name)
    if not tokens or not label:
        return False
    long_tokens = [t for t in tokens if len(t) >= 4]
    if long_tokens:
        return any(t in label for t in long_tokens)
    return all(t in label for t in tokens)  # only short tokens: require all


def resolve_company_website(company_name: str, *, search_fn, fetch_fn=None) -> str | None:
    """Find a company's OWN website via search, skipping aggregators/socials.

    Only returns a domain that is grounded to the company name (see
    _domain_matches_company); otherwise None, so a wrong domain never becomes a
    confidently-wrong 'verified' email."""
    if not company_name:
        return None
    query = f'"{company_name}" official website'
    try:
        results = search_fn(query, limit=6) or []
    except Exception as e:  # noqa: BLE001
        log.debug("website resolve failed for %r: %s", company_name, type(e).__name__)
        results = []
    for r in results:
        raw = r.get("url") or ""
        # Under SearXNG throttling these are GNews wrappers; unwrap to the real
        # site first so news.google.com never becomes the email domain.
        if scrape._is_gnews_url(raw):
            try:
                raw = scrape.resolve_gnews_url(raw) or ""
            except Exception as e:  # noqa: BLE001
                log.debug("website gnews resolve failed %r: %s", company_name, type(e).__name__)
                raw = ""
        dom = enrich.extract_domain(raw)  # None for aggregators / wrappers
        if dom and _domain_matches_company(dom, company_name):
            return f"https://{dom}"
    return None


# ---------------------------------------------------------------------------
# Orchestrator: profile -> companies + contacts + scored leads
# ---------------------------------------------------------------------------

def find_people(conn, icp: dict, icp_id: int | None, *, search_fn, fetch_fn=None,
                limit: int = 10, resolve_websites: bool = True) -> dict:
    """End-to-end people-first run.

    Returns {searched, found, leads_created, with_email}. Each found person
    becomes a company + contact + ICP-scored lead that flows through the normal
    draft/outreach pipeline.
    """
    from . import pipeline  # lazy: avoid an import cycle, reuse QUALIFY_THRESHOLD

    people_list = search_people(icp, search_fn=search_fn, limit=limit)
    language = (icp.get("languages") or ["en"])[0] if icp.get("languages") else "en"

    found = leads_created = with_email = 0
    for p in people_list:
        company_name = p["company_name"]
        website = (resolve_company_website(company_name, search_fn=search_fn,
                                           fetch_fn=fetch_fn)
                   if resolve_websites else None)
        cid = db.upsert_company(conn, {"name": company_name, "website": website,
                                       "source": "people_search"})
        company = db.get_company(conn, cid)

        domain = enrich.extract_domain(website) if website else None
        title = p.get("title")
        email = enrich.pick_best_email(p["name"], domain) if domain else None
        email_status = enrich.verify_email(email) if email else "unknown"

        contact = {
            "company_id": cid, "name": p["name"], "title": title,
            "seniority": icp_mod.seniority_of(title), "email": email,
            "email_status": email_status, "linkedin_url": p.get("linkedin_url"),
            "language": language, "source": "people_search",
        }
        contact_id = db.upsert_contact(conn, contact)
        found += 1
        if email:
            with_email += 1

        res = icp_mod.score_lead(company, contact, [], icp)
        status = ("disqualified" if res.get("disqualified")
                  else "qualified" if res["score"] >= pipeline.QUALIFY_THRESHOLD
                  else "new")
        db.upsert_lead(conn, {
            "company_id": cid, "contact_id": contact_id, "icp_id": icp_id,
            "score": res["score"], "icp_match": res["icp_match"],
            "signal_score": 0.0, "recency_score": 0.0,
            "reason": ("people-first match. " + (res.get("reason") or "")).strip(),
            "status": status,
        })
        leads_created += 1

    return {"searched": len(people_list), "found": found,
            "leads_created": leads_created, "with_email": with_email}
