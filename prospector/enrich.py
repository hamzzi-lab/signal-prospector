"""Contact enrichment waterfall.

For each company that has no contacts yet, find up to 3 decision-makers, guess a
best-effort email from the company domain, and validate that email for free via
an MX lookup. Nothing here fabricates: an unknown field stays None and a domain
with no mail records is marked, never invented.

Free-first by construction. Discovery uses the injected ``search_fn`` (SearXNG)
and team-page scraping uses ``fetch_fn`` (``prospector.scrape.fetch_text`` by default).
No paid API is ever called.

Pipeline per company:
1. LinkedIn search for CEO / MD / founder via the injected search_fn.
2. Scrape the company website team / about / leadership page via fetch_fn.
3. Extract person names + titles, prefer ICP titles and senior roles.
4. Guess an email from name + domain, set email_status via a free MX check.
5. Upsert the contacts into the Prospector DB (unless dry_run).
"""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

from . import db, icp as icp_mod, scrape

log = logging.getLogger("prospector.enrich")


# ---------------------------------------------------------------------------
# Domain extraction
# ---------------------------------------------------------------------------

# Aggregator / portal / search-wrapper hosts that are never a company's own
# mail domain. news.google.com is the Google News RSS article wrapper the search
# layer falls back to when SearXNG is throttled.
_SKIP_DOMAINS = (
    "argaam.com", "bayut.", "propertyfinder.", "dubizzle.", "aqar.fm",
    "linkedin.com", "facebook.com", "instagram.com", "twitter.com", "x.com",
    "news.google.", "google.com/", "youtube.com", "wikipedia.org",
)

# Website-builder / SaaS-platform hosts: a 'company.wixsite.com' subdomain is
# NOT the company's own mail domain, so guessing first.last@company.wixsite.com
# would target the platform, not the company. These are never a mail domain.
_BUILDER_HOSTS = (
    "wixsite.com", "wix.com", "wordpress.com", "godaddysites.com",
    "business.site", "weebly.com", "re-platform.io", "squarespace.com",
    "webflow.io", "blogspot.com", "myshopify.com", "webnode.", "jimdosite.com",
    "strikingly.com", "carrd.co", "tilda.ws", "site123.me", "yolasite.com",
    "github.io", "netlify.app", "vercel.app", "pages.dev",
)


def extract_domain(website: str | None) -> str | None:
    """Extract a clean mail-capable domain from a website URL.

    Returns None for empty input or known aggregator / social hosts (which are
    never the company's own email domain).
    """
    if not website:
        return None
    low = website.lower()
    for s in _SKIP_DOMAINS + _BUILDER_HOSTS:
        if s in low:
            return None
    url = website if "://" in website else f"https://{website}"
    try:
        parsed = urlparse(url)
        domain = (parsed.hostname or "").lower().removeprefix("www.")
        if domain and "." in domain:
            return domain
    except Exception:  # noqa: BLE001
        pass
    return None


# ---------------------------------------------------------------------------
# Email guessing
# ---------------------------------------------------------------------------

# Common patterns for Saudi / GCC companies, most-likely first.
EMAIL_PATTERNS = [
    "{first}.{last}@{domain}",       # john.smith@company.com
    "{first}@{domain}",              # john@company.com
    "{f}{last}@{domain}",            # jsmith@company.com
    "{first}{l}@{domain}",           # johns@company.com
    "{first}_{last}@{domain}",       # john_smith@company.com
    "{last}@{domain}",               # smith@company.com
]

_TITLE_PREFIX_RE = re.compile(r"^(dr|mr|mrs|ms|eng|prof|sheikh|hh|hrh)\.?\s+", re.I)

# An email local part is RFC-plausible: alnum runs joined by a single . _ or -,
# with no leading/trailing/double separator (and never a bare initial).
_VALID_LOCAL_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")


def _valid_local_part(email: str) -> bool:
    """True iff ``email`` has a syntactically plausible local part + a domain.

    Rejects the truncated-name artifacts ('bisrat.d.@domain', dot before @) and
    any empty / leading-dot / double-dot local so a guessed address that is not
    even well-formed is never produced or reported 'verified'."""
    local, _, dom = email.partition("@")
    if not local or not dom or "@" in dom:
        return False
    if local.startswith(".") or local.endswith(".") or ".." in local:
        return False
    if len(local) < 2:                       # a single-letter local is a bare initial
        return False
    return bool(_VALID_LOCAL_RE.fullmatch(local))


def guess_emails(full_name: str, domain: str) -> list[str]:
    """Generate candidate emails from a name and a domain, most-likely first.

    Only well-formed local parts are emitted: a LinkedIn-truncated surname (a
    bare initial, e.g. 'Bisrat D.') has no usable last name, so we fall back to
    ``{first}@domain`` instead of the RFC-invalid 'bisrat.d.@domain'."""
    if not domain or not full_name:
        return []

    # Clean honorifics, e.g. "Dr. Ahmed Al-Rashid" -> "Ahmed Al-Rashid".
    name = _TITLE_PREFIX_RE.sub("", full_name)
    parts = name.strip().split()
    if len(parts) < 2:
        return []

    first = parts[0].lower()
    last = parts[-1].lower()
    # Truncated surname (a bare initial like "d" / "d."): no usable last name.
    # Emit only {first}@domain (and only if that is itself well-formed).
    if re.fullmatch(r"[a-z]\.?", last):
        candidate = f"{first}@{domain}"
        return [candidate] if _valid_local_part(candidate) else []

    # Drop al-/el- prefix for the email local part (Al-Rashid -> rashid).
    # Match the optional hyphen so "al-rashid" -> "rashid" (not "-rashid").
    last_clean = re.sub(r"^(al|el)-?", "", last) or last
    f = first[0]
    l = last_clean[0]

    emails: list[str] = []
    for pattern in EMAIL_PATTERNS:
        email = pattern.format(first=first, last=last_clean, f=f, l=l, domain=domain)
        if email not in emails and _valid_local_part(email):
            emails.append(email)
    return emails


def pick_best_email(full_name: str, domain: str) -> str | None:
    """Return the single most likely email (first generated pattern)."""
    candidates = guess_emails(full_name, domain)
    return candidates[0] if candidates else None


# ---------------------------------------------------------------------------
# Free MX validation (no SMTP probing — port 25 is often blocked)
# ---------------------------------------------------------------------------

def _is_null_mx(answers) -> bool:
    """True iff the MX answer set is a single RFC 7505 'null MX' (``0 .``).

    A null MX (priority 0, exchange ``.``) means the domain explicitly refuses
    all mail, so it must be treated as invalid, never 'verified'. Each answer is
    rendered to text ("<pref> <exchange>") and the exchange compared against the
    root label; works for real dnspython rdata and for string test doubles.
    """
    items = list(answers or [])
    if not items:
        return False
    for ans in items:
        text = str(ans).strip()
        if not text:
            return False
        # Keep only the exchange (last whitespace-separated token), e.g.
        # "0 ." -> ".", "10 mail.acme.com." -> "mail.acme.com.". Then drop a
        # trailing root dot: a null MX exchange reduces to the empty string.
        exchange = text.split()[-1].rstrip(".")
        if exchange != "":
            return False
    return True


def verify_email(email: str | None) -> str:
    """Free deliverability hint for an email, based only on its domain's DNS.

    Returns one of the email_status values used by the DB layer:
      "verified" -- the domain publishes real MX records (can receive mail).
      "risky"    -- the domain resolves (A/AAAA) but has no MX records.
      "invalid"  -- the domain does not exist (NXDOMAIN) or publishes a null MX
                    (RFC 7505 ``0 .``: the domain explicitly refuses mail).
      "guessed"  -- any other error (timeout, no nameservers, bad input).

    No SMTP RCPT probing is done (outbound :25 is blocked in many environments), so this
    never confirms an individual mailbox, only that the domain can take mail.
    """
    if not email or "@" not in email:
        return "guessed"
    # A malformed local part (truncated-name 'bisrat.d.@', leading/double dot)
    # must never be reported 'verified' even when the domain has MX.
    if not _valid_local_part(email):
        return "guessed"
    domain = email.rsplit("@", 1)[-1].strip().lower()
    if not domain or "." not in domain:
        return "guessed"

    try:
        import dns.resolver  # local import so offline tests can monkeypatch it
    except Exception:  # noqa: BLE001 - dnspython missing: never fabricate "verified"
        return "guessed"

    resolver = dns.resolver
    # Exception classes published by the resolver (works for real dnspython and
    # for test fakes that mirror these attribute names).
    nxdomain = getattr(resolver, "NXDOMAIN", ())
    no_answer = tuple(c for c in (getattr(resolver, "NoAnswer", None),
                                  getattr(resolver, "NoNameservers", None)) if c)

    try:
        answers = resolver.resolve(domain, "MX")
        if answers:
            # RFC 7505: a lone null MX ("0 .") means the domain refuses mail.
            if _is_null_mx(answers):
                return "invalid"
            return "verified"
        return "risky"
    except Exception as mx_exc:  # noqa: BLE001
        # Classify the failure. NXDOMAIN -> invalid. No MX answer -> probe A.
        if nxdomain and isinstance(mx_exc, nxdomain):
            return "invalid"
        if no_answer and isinstance(mx_exc, no_answer):
            # Domain may exist without MX; an A record means it resolves (risky).
            try:
                a = resolver.resolve(domain, "A")
                return "risky" if a else "guessed"
            except Exception as a_exc:  # noqa: BLE001
                if nxdomain and isinstance(a_exc, nxdomain):
                    return "invalid"
                return "guessed"
        return "guessed"


# ---------------------------------------------------------------------------
# Honest, human-facing labels for email_status
#
# Every address the waterfall produces is a PATTERN GUESS (first.last@domain).
# verify_email only ever checks the DOMAIN (MX / A / NXDOMAIN), never the
# individual mailbox, so a raw "verified" badge overstates confidence. These
# labels keep the buyer honest about what was actually checked.
# ---------------------------------------------------------------------------

EMAIL_STATUS_LABELS = {
    "verified": "domain accepts mail (guessed address)",
    "risky":    "domain has no MX (guessed address)",
    "invalid":  "domain rejects mail",
    "guessed":  "unverified guess",
    "unknown":  "no email",
}


def email_status_label(status: str | None) -> str:
    """Human-honest label for an email_status (never claims a mailbox is verified)."""
    key = status or "unknown"
    return EMAIL_STATUS_LABELS.get(key, key)


# ---------------------------------------------------------------------------
# Decision-maker discovery
# ---------------------------------------------------------------------------

# Titles that mark a decision-maker (not a random employee). Longer multi-word
# variants come first so re.search prefers them over a bare abbreviation at the
# same position (e.g. "Chief Financial" before "CFO").
TARGET_TITLES = [
    "CEO", "Chief Executive", "Managing Director", "MD",
    "Founder", "Co-Founder", "Chairman", "Vice Chairman",
    "President", "General Manager", "GM", "Owner",
    "COO", "Chief Operating",
    "Chief Financial", "CFO",
    "Chief Technology", "Chief Technical", "CTO",
    "Chief Marketing", "CMO",
    "Chief Commercial", "Chief Revenue", "CRO", "CCO",
    "Chief Product", "CPO",
    "Chief Strategy", "Chief Development",
    "Chief Human", "CHRO",
    "Chief Investment", "Chief Information", "Chief Digital", "CIO", "CDO",
    "VP", "Vice President",
    "Director", "Head of",
    "Partner", "Principal",
]

TITLE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(t) for t in TARGET_TITLES) + r")\b",
    re.IGNORECASE,
)

_UNICODE_CTRL_RE = re.compile(
    r"[‎‏​‌‍‪-‮⁦-⁩﻿]"
)

_BAD_NAME_TOKENS = (
    "company", "group", "corp", "inc", "ltd", "llc", "real estate",
    "development", "investment", "holdings", "about", "team", "management",
    "contact", "email", "phone", "privacy", "policy", "careers",
)


def _clean_name(name: str) -> str:
    """Strip honorifics, control chars and collapse whitespace."""
    name = _TITLE_PREFIX_RE.sub("", name or "")
    name = _UNICODE_CTRL_RE.sub("", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name


def _is_valid_name(name: str) -> bool:
    """Heuristic: does this string look like a real person's name?"""
    if not name or len(name) < 4 or len(name) > 60:
        return False
    if len(name.split()) < 2:
        return False
    alpha_ratio = sum(c.isalpha() or c == " " for c in name) / len(name)
    if alpha_ratio < 0.8:
        return False
    low = name.lower()
    if any(b in low for b in _BAD_NAME_TOKENS):
        return False
    return True


# ---------------------------------------------------------------------------
# Company-grounding guard
#
# A LinkedIn search for '"ROSHN" CEO ... site:linkedin.com/in' also surfaces
# people who merely *mention* the company (a FORMER employer) or who share a
# token with it (someone *named* "Roshn"). Guessing an email at the company
# domain for those people is the worst failure mode for outbound, so before a
# candidate is kept we classify the snippet's relation to the target company and
# drop the two unambiguous non-matches. Mirrors the grounding gate already used
# in prospector/signals/deepen.py and social_resolve.py.
# ---------------------------------------------------------------------------

# A company mention preceded by one of these is a PAST employer, not current.
_FORMER_RE = re.compile(
    r"\b(?:former(?:ly)?|ex|previous(?:ly)?|past|retired|one[-\s]?time)\b",
    re.IGNORECASE,
)

# Generic corporate words that do not distinguish one company from another.
_GENERIC_COMPANY_TOKENS = frozenset({
    "group", "holding", "holdings", "company", "co", "real", "estate",
    "development", "developments", "investment", "investments", "projects",
    "international", "global", "national", "llc", "ltd", "inc", "the", "for",
    "and", "properties", "property", "capital", "ventures", "saudi", "arabia",
})

# Verdicts of _employer_relation that cause the candidate to be discarded.
_DROP_RELATIONS = frozenset({"absent", "former"})


def _distinctive_company_tokens(company: str) -> list[str]:
    """Return the company-name tokens that actually identify it (drop generics)."""
    raw = re.findall(r"[a-z0-9]+", (company or "").lower())
    toks = [w for w in raw if len(w) >= 3 and w not in _GENERIC_COMPANY_TOKENS]
    return toks or [w for w in raw if len(w) >= 3]


def _employer_relation(company: str, person_name: str, title: str, description: str) -> str:
    """Classify how a LinkedIn snippet relates a person to the TARGET company.

    Returns one of:
      "current" -- the target is the person's current employer (named in the
                   title/headline, or after an '@' / 'at ' / 'experience:').
      "other"   -- the target is mentioned with no 'former' marker but is not
                   clearly the current employer; kept (e.g. a dual-role acting
                   CEO whose headline leads with the other org).
      "former"  -- the target appears only as a past employer ("Former X GCEO").
      "absent"  -- the target is gone once the person's own name is removed,
                   i.e. a name collision (someone *named* like the company).

    Only "absent" and "former" are dropped (see _DROP_RELATIONS): the guard
    favours precision on the email domain without nuking genuine employees.
    """
    tokens = _distinctive_company_tokens(company)
    if not tokens:
        return "current"  # nothing to ground against -> never block

    def _norm(s: str) -> str:
        return _UNICODE_CTRL_RE.sub("", s or "").lower()

    title_n = _norm(title)
    desc_n = _norm(description)
    # Remove the person's own name tokens so the company is matched as an
    # EMPLOYER, not as part of the person's name. Names overlapping a company
    # token are stripped too: a missed real employee (rare) is a far cheaper
    # error than emailing the wrong person at the company's domain.
    for w in re.findall(r"[a-z0-9]+", _norm(person_name)):
        if len(w) >= 2:
            title_n = re.sub(r"\b" + re.escape(w) + r"\b", " ", title_n)
            desc_n = re.sub(r"\b" + re.escape(w) + r"\b", " ", desc_n)

    hay = title_n + "   " + desc_n
    if not all(tok in hay for tok in tokens):
        return "absent"

    distinct = re.escape(max(tokens, key=len))

    # FORMER-employer spans first: a former/ex/previously marker shortly
    # followed by the company token (the window stops at clause separators so a
    # 'former' in one phrase does not bind to the company in a distant phrase).
    # 'Former CEO at ROSHN' / 'Ex-ROSHN' / 'Former ROSHN CEO' is the STANDARD
    # LinkedIn headline for a departed exec; the bare company token AND the
    # 'at <company>' that live INSIDE that phrase would otherwise short-circuit
    # to 'current' below. So we identify the former spans, strip them, and test
    # the current-employer signals only on what REMAINS (the genuinely-current
    # mentions). This is the fix for 'Former CEO at ROSHN' -> wrong-domain email.
    former_span = re.compile(
        _FORMER_RE.pattern + r"[^.|·]{0,24}?" + distinct, re.IGNORECASE)
    had_former = bool(former_span.search(hay))
    title_res = former_span.sub(" ", title_n)
    hay_res = former_span.sub(" ", hay)

    def _is_current(t_n: str, h: str) -> bool:
        """Current-employer signal on the former-span-stripped residual."""
        return bool(
            re.search(distinct, t_n)
            or re.search(r"(?:@\s*|\bat\s+|experience\s*:?\s*|الخبرة[:\s]*)" + distinct, h)
            or re.search(distinct + r"[^|]{0,40}\|\s*linkedin", h)
        )

    if _is_current(title_res, hay_res):
        return "current"
    if had_former:
        return "former"
    return "other"


# ---------------------------------------------------------------------------
# Search-result LinkedIn detection (resilient to the Google News RSS fallback)
#
# When SearXNG is throttled the search backbone returns LinkedIn profiles behind
# a news.google.com/rss/articles wrapper. Because every people query is
# constrained to ``site:linkedin.com/in`` those wrappers ARE LinkedIn profiles;
# dropping them would make people discovery return nothing whenever SearXNG is
# down. Shared by search_linkedin_leaders (company-first) and prospector.people.
# ---------------------------------------------------------------------------

def is_linkedin_profile_result(url: str, title: str) -> bool:
    """A direct linkedin.com/in result, or a GNews wrapper around one."""
    if "linkedin.com/in/" in (url or ""):
        return True
    if scrape._is_gnews_url(url or ""):
        t = title or ""
        return "linkedin" in t.lower() or " - " in t or " | " in t
    return False


def resolve_profile_url(url: str) -> str | None:
    """Real linkedin.com/in URL for a kept result (unwrap a GNews wrapper).

    Returns None rather than store the wrapper as if it were the profile."""
    if "linkedin.com/in/" in (url or ""):
        return url.split("?")[0]
    try:
        resolved = scrape.resolve_gnews_url(url)
    except Exception as e:  # noqa: BLE001 - resolution must never break discovery
        log.debug("gnews resolve failed %s: %s", url, type(e).__name__)
        resolved = None
    if resolved and "linkedin.com/in/" in resolved:
        return resolved.split("?")[0]
    return None


def search_linkedin_leaders(company_name: str, geo: str = "", *, search_fn, limit: int = 5) -> list[dict]:
    """Find company leaders on LinkedIn via the injected search_fn.

    Returns up to 3 contact dicts: {name, title, linkedin_url, source}. Each
    candidate is grounded to the target company (see _employer_relation): people
    who only ever worked there in the past, or who merely share a name token with
    it, are discarded so the email waterfall never targets the wrong domain.
    """
    if not company_name or search_fn is None:
        return []

    location = f" {geo}" if geo else " Saudi Arabia"
    queries = [
        f'"{company_name}" CEO OR "Managing Director" OR founder site:linkedin.com/in',
        f'"{company_name}"{location} CEO OR MD OR "General Manager" site:linkedin.com/in',
    ]

    contacts: list[dict] = []
    seen_names: set[str] = set()
    for query in queries:
        try:
            results = search_fn(query, limit=limit) or []
        except Exception as e:  # noqa: BLE001 - a flaky backend must not kill enrichment
            log.debug("search_fn failed for %r: %s", query[:50], type(e).__name__)
            results = []

        for r in results:
            url = (r.get("url") or "")
            title_text = r.get("title") or ""
            desc = r.get("description") or ""

            if not is_linkedin_profile_result(url, title_text):
                continue

            # LinkedIn title shape: "Ahmed Al-Rashid - CEO - ROSHN | LinkedIn".
            # Split on a space-padded dash so an intra-name hyphen (Al-Rashid)
            # is preserved; the first segment is the person's name.
            clean_title = re.sub(r"\s*[|]\s*LinkedIn\s*$", "", title_text, flags=re.I)
            segments = re.split(r"\s+[-–—]\s+", clean_title)
            name = _clean_name(segments[0].split("|")[0].strip())
            if name and name == name.lower():
                name = name.title()
            if not _is_valid_name(name):
                continue

            # Ground the candidate to the target company: drop former employers
            # and name collisions so the email guess never hits the wrong domain.
            if _employer_relation(company_name, name, title_text, desc) in _DROP_RELATIONS:
                log.debug("dropping %r: not a current %s employee", name, company_name)
                continue

            # Title = first segment after the name that contains a title keyword
            # (reuse the same space-padded-dash segmentation used for the name).
            title = ""
            if len(segments) >= 2:
                for seg in segments[1:]:
                    seg = seg.strip()
                    if TITLE_PATTERN.search(seg):
                        title = seg[:80]
                        break
            if not title:
                desc_hit = TITLE_PATTERN.search(desc)
                if desc_hit:
                    start = max(0, desc_hit.start())
                    end = min(len(desc), desc_hit.end() + 30)
                    title = desc[start:end].split("\n")[0].strip()[:80]

            title = _UNICODE_CTRL_RE.sub("", title).strip()
            # Cut a trailing employer / qualifier suffix while preserving titles
            # that legitimately contain a preposition ("Head of X", "VP of X"):
            # only "@", "|", "·" separators and a trailing " at <Company>".
            title = re.split(r"\s*[@|·]\s*", title)[0].strip()
            title = re.sub(r"\s+at\s+.+$", "", title, flags=re.I).strip()
            if len(title) > 60:
                title = title[:60].rsplit(" ", 1)[0].rstrip(" ,.-")
            if len(title) > 30:
                title = re.sub(r"\s+(at|of|for|in|with)\s+.*$", "", title, flags=re.I)
            if not title:
                title = "Executive"

            name_lower = name.lower()
            if name_lower in seen_names:
                continue
            seen_names.add(name_lower)

            contacts.append({
                "name": name,
                "title": title,
                "linkedin_url": resolve_profile_url(url),  # unwrap GNews, drop params
                "source": "linkedin_search",
            })

        if contacts:
            break  # first query already yielded results

    return contacts[:3]


# Common team-page paths, ordered by likelihood.
_TEAM_PATHS = [
    "/about", "/about-us", "/team", "/our-team", "/leadership",
    "/management", "/board", "/about/team", "/about/leadership",
    "/en/about", "/en/about-us", "/en/team",
]


def scrape_team_page(website: str | None, *, fetch_fn=None) -> list[dict]:
    """Find and scrape the company team/about/leadership page.

    ``fetch_fn`` takes a URL and returns clean text (defaults to
    ``prospector.scrape.fetch_text``). Returns up to 5 {name, title, source} dicts.
    """
    domain = extract_domain(website)
    if not domain:
        return []
    if fetch_fn is None:
        fetch_fn = scrape.fetch_text

    base_url = f"https://{domain}"

    def _fetch(url: str) -> str | None:
        try:
            return fetch_fn(url)
        except Exception as e:  # noqa: BLE001
            log.debug("fetch_fn failed %s: %s", url, type(e).__name__)
            return None

    # Use the homepage to discover which team path actually exists.
    homepage = _fetch(base_url) or ""
    found_path = "/about"
    if homepage:
        low = homepage.lower()
        for path in _TEAM_PATHS:
            if path in low:
                found_path = path
                break

    content = _fetch(f"{base_url}{found_path}")
    if (not content or len(content) < 200) and found_path != "/about-us":
        content = _fetch(f"{base_url}/about-us")
    if not content or len(content) < 200:
        return []

    people = extract_people_from_text(content)
    for p in people:
        p["source"] = "website_team"
    return people[:5]


def extract_people_from_text(text: str) -> list[dict]:
    """Extract {name, title} pairs from scraped team-page text."""
    contacts: list[dict] = []
    seen: set[str] = set()

    def _add(name: str, title: str) -> None:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            contacts.append({"name": name, "title": title})

    lines = (text or "").split("\n")
    for i, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line or len(line) > 200:
            continue

        matched = False
        # Same-line "Name <sep> Title" (and the reverse "Title <sep> Name").
        if TITLE_PATTERN.search(line):
            for sep in [" - ", " – ", " — ", ", ", " | "]:
                if sep in line:
                    parts = line.split(sep, 1)
                    name_candidate = _clean_name(parts[0].strip())
                    title_candidate = parts[1].strip()[:80]
                    if _is_valid_name(name_candidate) and TITLE_PATTERN.search(title_candidate):
                        _add(name_candidate, title_candidate)
                        matched = True
                        break
                    name_candidate = _clean_name(parts[1].strip())
                    title_candidate = parts[0].strip()[:80]
                    if _is_valid_name(name_candidate) and TITLE_PATTERN.search(title_candidate):
                        _add(name_candidate, title_candidate)
                        matched = True
                        break

        # Name on one line, title on the next (the line itself is title-free).
        if not matched and not TITLE_PATTERN.search(line) \
                and _is_valid_name(line) and i + 1 < len(lines):
            next_line = lines[i + 1].strip()
            if TITLE_PATTERN.search(next_line) and len(next_line) < 100:
                _add(_clean_name(line), next_line[:80])

    return contacts


# ---------------------------------------------------------------------------
# Title preference (ICP-aware)
# ---------------------------------------------------------------------------

def _title_priority(title: str | None, icp_titles: list[str]) -> int:
    """Lower is better. ICP-title match wins, then senior seniority."""
    t = (title or "").lower()
    if icp_titles and any(it and it.lower() in t for it in icp_titles):
        return 0
    seniority = icp_mod.seniority_of(title)
    rank = {"c_suite": 1, "founder": 1, "vp": 2, "director": 3, "head": 3,
            "manager": 4, "other": 5}
    return rank.get(seniority, 5)


# ---------------------------------------------------------------------------
# Firmographics (industry / size / hq_geo) so the scorer's buyer-fit axes fire
# ---------------------------------------------------------------------------

# "51-200 employees", "10,001+ employees", "1,001 to 5,000 employees"
_SIZE_RE = re.compile(
    r"\b(\d{1,3}(?:,\d{3})*)\s*(?:[-–]|to)\s*(\d{1,3}(?:,\d{3})*)\s*employees\b",
    re.IGNORECASE,
)
_SIZE_PLUS_RE = re.compile(r"\b(\d{1,3}(?:,\d{3})*)\+\s*employees\b", re.IGNORECASE)


def _heuristic_firmographics(text: str, icp: dict) -> dict:
    """Pull firmographics from page text with cheap, never-fabricate heuristics."""
    out: dict = {}
    low = (text or "").lower()
    m = _SIZE_RE.search(text or "")
    if m:
        out["size_estimate"] = f"{m.group(1).replace(',', '')}-{m.group(2).replace(',', '')}"
    else:
        mp = _SIZE_PLUS_RE.search(text or "")
        if mp:
            out["size_estimate"] = f"{mp.group(1).replace(',', '')}+"
    for g in (icp.get("geos") or []):
        if g and g.lower() in low:
            out["hq_geo"] = g
            break
    for ind in (icp.get("industries") or []):
        if ind and ind.lower() in low:
            out["industry"] = ind
            break
    return out


def _llm_firmographics(text: str, icp: dict) -> dict | None:
    """Extract firmographics via DeepSeek (null for unknown; never fabricate)."""
    from . import config, llm
    if not config.have_llm():
        return None
    prompt = (
        "From this company's website text, extract firmographics. Use only what the "
        "text states; use null if unknown (do not guess).\n"
        "Return JSON: {\"industry\": str|null, \"size_estimate\": str|null "
        "(an employee band like '51-200' or '1000+'), \"hq_geo\": str|null "
        "(country or city), \"description\": str|null (one factual sentence)}.\n\n"
        f"TEXT:\n{text[:6000]}"
    )
    try:
        data = llm.json_complete(prompt, max_tokens=300, temperature=0.0, timeout=40)
    except Exception as e:  # noqa: BLE001
        log.debug("firmographics LLM failed: %s", type(e).__name__)
        return None
    if not isinstance(data, dict):
        return None
    clean = {}
    for k in ("industry", "size_estimate", "hq_geo", "description"):
        v = data.get(k)
        if isinstance(v, str) and v.strip() and v.strip().lower() not in ("null", "n/a", "unknown"):
            clean[k] = v.strip()
    return clean or None


def enrich_firmographics(company: dict, icp: dict, *, fetch_fn=None,
                         text: str | None = None) -> dict:
    """Infer {industry, size_estimate, hq_geo, description} for a company.

    Free-first: heuristics over the homepage text, then DeepSeek to fill any gaps.
    ``text`` may be supplied (reusing an already-scraped page); otherwise the
    homepage is fetched via ``fetch_fn``. Returns {} when nothing is found.
    """
    icp = icp or {}
    if text is None:
        website = company.get("website")
        text = ""
        if website and fetch_fn:
            try:
                text = fetch_fn(website) or ""
            except Exception as e:  # noqa: BLE001
                log.debug("firmographics fetch failed: %s", type(e).__name__)
                text = ""
    text = (text or "")[:6000]
    if not text:
        return {}
    out = _heuristic_firmographics(text, icp)
    llm_data = _llm_firmographics(text, icp)
    if llm_data:
        for k, v in llm_data.items():
            if v and not out.get(k):
                out[k] = v
    return out


# ---------------------------------------------------------------------------
# Enrich a single company
# ---------------------------------------------------------------------------

def enrich_company(conn, company: dict, icp: dict, *, search_fn, fetch_fn=None,
                   dry_run: bool = False, resolve_website_fn=None) -> list[dict]:
    """Find up to 3 decision-makers for one company and upsert them.

    Returns the contact dicts (each with name/title/email/email_status/...),
    sorted so ICP-title and senior contacts come first.

    ``resolve_website_fn`` (injected, e.g. people.resolve_company_website, so
    enrich never imports people) lets a signal-sourced company with NO website
    still get an email in this primary pass: when there is no domain, the site
    is resolved (grounded) before the email guess, instead of leaving the
    contact email='unknown' until a separate nightly re-enrich. Honesty-safe: a
    domain that does not ground to the company name yields no email, never a
    fabricated one.
    """
    icp = icp or {}
    cid = company.get("id")
    name = company.get("name") or ""
    geo = company.get("hq_geo") or company.get("city") or ""
    website = company.get("website") or ""
    domain = extract_domain(website) or (company.get("domain") or None)
    icp_titles = icp.get("titles") or []
    language = (icp.get("languages") or ["en"])[0] if icp.get("languages") else "en"

    all_contacts: list[dict] = []
    existing_names: set[str] = set()

    # Strategy 1: LinkedIn search.
    for c in search_linkedin_leaders(name, geo, search_fn=search_fn):
        key = c["name"].lower()
        if key not in existing_names:
            existing_names.add(key)
            all_contacts.append(c)

    # Strategy 2: website team page (only with a real domain).
    if website:
        for tc in scrape_team_page(website, fetch_fn=fetch_fn):
            key = tc["name"].lower()
            if key not in existing_names:
                existing_names.add(key)
                all_contacts.append(tc)

    if not all_contacts:
        return []

    # Prefer ICP titles / senior roles, keep at most 3.
    all_contacts.sort(key=lambda c: _title_priority(c.get("title"), icp_titles))
    all_contacts = all_contacts[:3]

    # No domain yet (signal-sourced company with no website): resolve its own
    # site now so this primary pass can emit an email, not depend on re-enrich.
    if not domain and resolve_website_fn and name:
        try:
            resolved = resolve_website_fn(name)
        except Exception as e:  # noqa: BLE001 - a flaky resolver must not kill enrichment
            log.debug("enrich website resolve failed %s: %s", name, type(e).__name__)
            resolved = None
        if resolved:
            domain = extract_domain(resolved)
            if domain and not dry_run and cid is not None:
                db.upsert_company(conn, {"name": name, "website": resolved})

    # Email guess + free MX validation + seniority.
    for contact in all_contacts:
        contact.setdefault("language", language)
        contact["seniority"] = icp_mod.seniority_of(contact.get("title"))
        if domain and not contact.get("email"):
            contact["email"] = pick_best_email(contact["name"], domain)
        if contact.get("email"):
            contact["email_status"] = verify_email(contact["email"])
        else:
            contact["email_status"] = "unknown"

    if not dry_run and cid is not None:
        for contact in all_contacts:
            db.upsert_contact(conn, {
                "company_id": cid,
                "name": contact["name"],
                "title": contact.get("title"),
                "seniority": contact.get("seniority"),
                "email": contact.get("email"),
                "email_status": contact.get("email_status", "unknown"),
                "phone": contact.get("phone"),
                "linkedin_url": contact.get("linkedin_url"),
                "language": contact.get("language", language),
                "source": contact.get("source"),
            })

    return all_contacts


# ---------------------------------------------------------------------------
# Pipeline over many companies
# ---------------------------------------------------------------------------

def _companies_needing_contacts(conn, limit: int, company_ids):
    if company_ids:
        rows = conn.execute(
            "SELECT * FROM companies WHERE id IN (%s) ORDER BY id"
            % ",".join("?" for _ in company_ids),
            list(company_ids),
        ).fetchall()
        return [dict(r) for r in rows]
    rows = conn.execute(
        """SELECT c.* FROM companies c
           LEFT JOIN contacts co ON co.company_id = c.id
           WHERE co.id IS NULL
           ORDER BY
               CASE WHEN c.website IS NOT NULL AND c.website != '' THEN 0 ELSE 1 END,
               c.id
           LIMIT ?""",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def run_enrichment(conn, icp: dict, *, search_fn, fetch_fn=None, limit: int = 20,
                   company_ids=None, resolve_website_fn=None) -> dict:
    """Enrich companies that have no contacts (or the given company_ids).

    ``resolve_website_fn`` is threaded to enrich_company so a signal-sourced,
    website-less company can still get an email in this pass.

    Returns {processed, enriched, contacts_found}.
    """
    rows = _companies_needing_contacts(conn, limit, company_ids)

    processed = enriched = contacts_found = firmographics = 0
    for company in rows:
        processed += 1
        try:
            contacts = enrich_company(
                conn, company, icp, search_fn=search_fn, fetch_fn=fetch_fn,
                resolve_website_fn=resolve_website_fn,
            )
        except Exception as e:  # noqa: BLE001 - one bad company must not kill the run
            log.warning("enrich_company failed for %s: %s",
                        company.get("name"), type(e).__name__)
            contacts = []
        if contacts:
            enriched += 1
            contacts_found += len(contacts)
        # Firmographics so the scorer's industry/size/geo axes can fire.
        try:
            firmo = enrich_firmographics(company, icp, fetch_fn=fetch_fn)
            if firmo and company.get("id"):
                db.update_company_firmographics(conn, company["id"], **firmo)
                firmographics += 1
        except Exception as e:  # noqa: BLE001
            log.debug("firmographics failed for %s: %s",
                      company.get("name"), type(e).__name__)

    return {
        "processed": processed,
        "enriched": enriched,
        "contacts_found": contacts_found,
        "firmographics": firmographics,
    }


def re_enrich_contacts(conn, *, search_fn=None, fetch_fn=None,
                       resolve_website_fn=None, limit: int = 50) -> dict:
    """Retry email resolution for contacts that have no (or only a weak) email.

    The headline case: a people-first contact whose company had no resolvable
    website when first found (SearXNG throttled) so the email stayed 'unknown'.
    On retry, ``resolve_website_fn`` (injected, e.g. people.resolve_company_website,
    so enrich never imports people) finds the company site, the email is guessed
    from the domain and MX-validated, and upsert_contact upgrades it (never
    downgrades a better existing email). Nothing is fabricated: no domain -> the
    contact keeps no email.

    Returns {processed, websites_resolved, emails_found}.
    """
    rows = conn.execute(
        """SELECT ct.id, ct.name, ct.email, ct.email_status, ct.title, ct.language,
                  c.id AS company_id, c.name AS company_name, c.website, c.domain
           FROM contacts ct JOIN companies c ON c.id = ct.company_id
           WHERE (ct.email IS NULL OR TRIM(ct.email) = '' OR ct.email_status = 'unknown')
           ORDER BY ct.id LIMIT ?""",
        (limit,),
    ).fetchall()

    processed = websites_resolved = emails_found = 0
    for r in rows:
        processed += 1
        name = r["name"]
        domain = extract_domain(r["website"]) or (r["domain"] or None)

        if not domain and resolve_website_fn:
            try:
                website = resolve_website_fn(r["company_name"])
            except Exception as e:  # noqa: BLE001 - a flaky resolver must not kill the sweep
                log.debug("re-enrich website resolve failed %s: %s",
                          r["company_name"], type(e).__name__)
                website = None
            if website:
                # Persist the site (upsert dedups by name; domain stays None so it
                # matches the existing row and COALESCE-fills the website).
                db.upsert_company(conn, {"name": r["company_name"], "website": website})
                websites_resolved += 1
                domain = extract_domain(website)

        if not domain or not name:
            continue
        email = pick_best_email(name, domain)
        if not email:
            continue
        status = verify_email(email)
        db.upsert_contact(conn, {
            "company_id": r["company_id"], "name": name, "email": email,
            "email_status": status, "language": r["language"] or "en",
            "source": "re_enrich",
        })
        # Count a win only when the contact now actually carries this email.
        fresh = conn.execute("SELECT email FROM contacts WHERE id=?", (r["id"],)).fetchone()
        if fresh and (fresh["email"] or "").strip() == email:
            emails_found += 1

    return {"processed": processed, "websites_resolved": websites_resolved,
            "emails_found": emails_found}
