"""Offline tests for prospector.people — the people-first prospecting entry point.

The user's mental model: "target a precise LinkedIn profile -> find the matching
people -> scrape their info -> find the email -> contact them." Unlike the
company-first enrich path (known website -> find leaders), people-first starts
from an ICP person-profile (titles + geo + industry), finds PEOPLE on LinkedIn,
and must EXTRACT each person's current company from the snippet before it can
resolve a domain and guess an email.

No live network: search_fn / fetch_fn are fakes, the DB is in-memory sqlite.
"""

from __future__ import annotations

from prospector import db, people, icp as icp_mod


# ---------------------------------------------------------------------------
# build_people_queries: turn an ICP into linkedin.com/in search queries
# ---------------------------------------------------------------------------

def test_build_people_queries_uses_titles_geo_and_site_filter():
    icp = icp_mod.default_icp(
        titles=["CMO", "Head of Marketing"],
        geos=["Saudi Arabia"],
        industries=["real estate"],
    )
    queries = people.build_people_queries(icp)
    assert queries, "expected at least one query"
    joined = " ".join(queries).lower()
    assert "site:linkedin.com/in" in joined
    assert "cmo" in joined or "head of marketing" in joined
    assert "saudi arabia" in joined
    # real estate context narrows the search
    assert "real estate" in joined


def test_build_people_queries_handles_empty_icp():
    # No titles/geo: still produce a usable (broad) linkedin query, never crash.
    queries = people.build_people_queries(icp_mod.default_icp())
    assert queries
    assert all("linkedin.com/in" in q for q in queries)


# ---------------------------------------------------------------------------
# extract_person_company: the new hard part (current employer from a snippet)
# ---------------------------------------------------------------------------

# (name, title, description, expected_company_or_None)
_COMPANY_CASES = [
    # "@ Company" in the description
    ("Nadia Karim",
     "Nadia Karim | Corporate Finance & Strategy",
     "Nadia Karim. Chief Financial Officer @ ROSHN | Treasury & Governance.",
     "ROSHN"),
    # "at Company" in the description, stops at the sentence boundary
    ("Ahmed Al-Rashid",
     "Ahmed Al-Rashid - CEO - ACME Holding | LinkedIn",
     "CEO at ACME Holding. Riyadh.",
     "ACME Holding"),
    # company is the trailing title segment (after the role), not the role itself
    ("Peter Hallow",
     "Peter Hallow - Executive Director - Sales - ROSHN | LinkedIn",
     "Executive Director - Sales - ROSHN. Head of Development Sales.",
     "ROSHN"),
    # title headline is just the company
    ("Alan Pierce",
     "Alan Pierce - ROSHN l روشن | LinkedIn",
     "As a transformative C-level Real Estate Executive ...",
     "ROSHN"),
    # no company anywhere -> never fabricate
    ("Jane Smith",
     "Jane Smith - Marketing Director | LinkedIn",
     "Marketing Director. Dubai, United Arab Emirates.",
     None),
]


def test_extract_person_company():
    for name, title, desc, expected in _COMPANY_CASES:
        got = people.extract_person_company(name, title, desc)
        if expected is None:
            assert got is None, f"{name}: fabricated {got!r}"
        else:
            assert got and expected.lower() in got.lower(), \
                f"{name}: got {got!r}, expected ~{expected!r}"


# Real verbatim snippets from the live KSA marketing-director query. The first is
# a RECALL win (company sits after the LinkedIn 'experience:/الخبرة:' marker); the
# next two are PRECISION wins (a buzzword/role tail must never become a company).
_COMPANY_CASES_V2 = [
    ("Noura AlShorafa",
     "Noura AlShorafa - Marketing director in the Realestate industry | LinkedIn",
     "Marketing director in the Realestate industry · الخبرة: Ezdihar Real-estate "
     "... Saudi Arabia developed the name, brand", "Ezdihar"),
    ("Ramy Mustafa",
     "Ramy Mustafa - Marketing Director - Strategic | Innovation | Collaboration",
     "Accomplished Marketing Director with over 15 years of experience.", None),
    ("Rabea Najeeb",
     "Rabea Najeeb - Investment & Commercial Manager / Leasing & Sales ...",
     "Rabea Najeeb. Investment & Commercial Manager / Leasing & Sales & Marketing "
     "Director / Managing Commercial & Residential", None),
]


def test_extract_person_company_precision_and_experience_marker():
    for name, title, desc, expected in _COMPANY_CASES_V2:
        got = people.extract_person_company(name, title, desc)
        if expected is None:
            assert got is None, f"{name}: false-positive company {got!r}"
        else:
            assert got and expected.lower() in got.lower(), \
                f"{name}: got {got!r}, expected ~{expected!r}"


# ---------------------------------------------------------------------------
# search_people: profile -> people with extracted company
# ---------------------------------------------------------------------------

def _fake_people_search():
    results = [
        {"url": "https://sa.linkedin.com/in/ahmed",
         "title": "Ahmed Al-Rashid - Chief Marketing Officer - ACME Holding | LinkedIn",
         "description": "CMO at ACME Holding. Riyadh, Saudi Arabia."},
        {"url": "https://sa.linkedin.com/in/lina",
         "title": "Lina Said - Head of Marketing - Diriyah Company | LinkedIn",
         "description": "Head of Marketing at Diriyah Company, Riyadh."},
        {"url": "https://example.com/blog",  # not a linkedin profile -> skipped
         "title": "Top CMOs in Saudi real estate",
         "description": "A listicle."},
    ]

    def search_fn(query, *, limit=10, time_range=None, language=None):
        return results
    return search_fn


def test_search_people_accepts_gnews_wrapped_linkedin_results(monkeypatch):
    # When SearXNG is throttled the search backbone falls back to Google News RSS,
    # which returns LinkedIn profiles behind a news.google.com/rss/articles wrapper.
    # Those must still be accepted (the query is constrained to site:linkedin.com/in),
    # otherwise people-find silently returns nothing whenever SearXNG is down.
    import prospector.scrape as scrape
    monkeypatch.setattr(
        scrape, "resolve_gnews_url",
        lambda u: "https://sa.linkedin.com/in/rami-tayyib",  # best-effort unwrap
    )

    wrapped = [{
        "url": "https://news.google.com/rss/articles/CBMiXkFVX3lxTE96TkIwS0l",
        "title": "Rami A.Tayyib - Marketing Director at Kinan | LinkedIn",
        "description": "Marketing Director at Kinan International Real Estate, Riyadh.",
    }]

    def search_fn(query, *, limit=10, time_range=None, language=None):
        return wrapped

    icp = icp_mod.default_icp(titles=["Marketing Director"], geos=["Saudi Arabia"])
    found = people.search_people(icp, search_fn=search_fn, limit=10)
    assert found, "GNews-wrapped LinkedIn results must not be dropped"
    p = found[0]
    assert p["name"] == "Rami A.Tayyib"
    assert "kinan" in p["company_name"].lower()
    # the wrapper was resolved to a real linkedin.com/in url (best-effort)
    assert "linkedin.com/in/" in p["linkedin_url"]


def test_search_people_returns_people_with_company():
    icp = icp_mod.default_icp(titles=["CMO"], geos=["Saudi Arabia"])
    found = people.search_people(icp, search_fn=_fake_people_search(), limit=10)
    names = {p["name"] for p in found}
    assert "Ahmed Al-Rashid" in names
    assert "Lina Said" in names
    # every returned person carries a company + a linkedin url; non-profiles dropped
    for p in found:
        assert p["company_name"]
        assert "linkedin.com/in/" in p["linkedin_url"]
    by_name = {p["name"]: p for p in found}
    assert "acme" in by_name["Ahmed Al-Rashid"]["company_name"].lower()


# ---------------------------------------------------------------------------
# resolve_company_website: company name -> own domain (best-effort, free)
# ---------------------------------------------------------------------------

def test_resolve_company_website_picks_own_domain_not_aggregator():
    def search_fn(query, *, limit=10, time_range=None, language=None):
        return [
            {"url": "https://www.linkedin.com/company/acme", "title": "ACME on LinkedIn"},
            {"url": "https://acme-holding.com/about", "title": "ACME Holding - Official"},
        ]
    site = people.resolve_company_website("ACME Holding", search_fn=search_fn)
    assert site and "acme-holding.com" in site
    assert "linkedin.com" not in site


def test_resolve_company_website_returns_none_when_only_aggregators():
    def search_fn(query, *, limit=10, time_range=None, language=None):
        return [{"url": "https://www.bayut.com/x", "title": "x"},
                {"url": "https://linkedin.com/company/y", "title": "y"}]
    assert people.resolve_company_website("Ghost Co", search_fn=search_fn) is None


def test_resolve_company_website_resolves_gnews_wrapper(monkeypatch):
    # Under SearXNG throttling the website search ALSO returns GNews wrappers.
    # The wrapper host (news.google.com) must never become the email domain; the
    # wrapper is resolved to the company's real site first.
    import prospector.scrape as scrape
    monkeypatch.setattr(scrape, "resolve_gnews_url",
                        lambda u: "https://www.kinan.example/about")

    def search_fn(query, *, limit=10, time_range=None, language=None):
        return [{"url": "https://news.google.com/rss/articles/XYZ", "title": "Kinan"}]

    site = people.resolve_company_website("Kinan", search_fn=search_fn)
    assert site and "kinan.example" in site
    assert "google.com" not in site


def test_resolve_company_website_rejects_unrelated_domain(monkeypatch):
    # A GNews wrapper for '"Kinan" official website' can resolve to an unrelated
    # news article (e.g. neurologylive.com). Its domain shares no token with the
    # company name, so it must be rejected -> None (better no email than a
    # confidently-wrong 'verified' one at the wrong company).
    import prospector.scrape as scrape
    monkeypatch.setattr(scrape, "resolve_gnews_url",
                        lambda u: "https://www.neurologylive.com/some-article")

    def search_fn(query, *, limit=10, time_range=None, language=None):
        return [{"url": "https://news.google.com/rss/articles/XYZ", "title": "Kinan"}]

    assert people.resolve_company_website("Kinan", search_fn=search_fn) is None


def test_resolve_company_website_accepts_name_token_match():
    # A real domain that contains a distinctive token of the company name is kept.
    def search_fn(query, *, limit=10, time_range=None, language=None):
        return [{"url": "https://www.diriyah.sa/en", "title": "Diriyah"}]
    site = people.resolve_company_website("Diriyah Company", search_fn=search_fn)
    assert site and "diriyah.sa" in site


def test_domain_matches_company_rejects_builder_subdomain():
    """A company name token as a SUBDOMAIN of a website-builder/SaaS host is not
    the company's own domain (rafal.re-platform.io is NOT RAFAL's mail domain)."""
    assert people._domain_matches_company("rafal.re-platform.io", "RAFAL Real Estate") is False
    assert people._domain_matches_company("roshn.wordpress.com", "ROSHN") is False
    # The token in the registrable label is still accepted.
    assert people._domain_matches_company("kinan.example", "Kinan") is True
    assert people._domain_matches_company("acme-holding.com", "ACME Holding") is True


def test_resolve_company_website_skips_builder_host_for_real_domain(monkeypatch):
    """When a builder subdomain out-ranks the real domain in search results, the
    real registrable domain is chosen, never the SaaS host."""
    def search_fn(query, *, limit=10, time_range=None, language=None):
        return [{"url": "https://rafal.re-platform.io", "title": "RAFAL"},
                {"url": "https://www.rafal.sa/en", "title": "RAFAL Official"}]
    site = people.resolve_company_website("RAFAL Real Estate", search_fn=search_fn)
    assert site and "rafal.sa" in site
    assert "re-platform" not in site


# ---------------------------------------------------------------------------
# find_people: end-to-end orchestrator -> companies + contacts + scored leads
# ---------------------------------------------------------------------------

class _NoMX:
    """A dns.resolver stand-in: every domain has an MX (emails -> 'verified')."""
    class NXDOMAIN(Exception): ...
    class NoAnswer(Exception): ...
    class NoNameservers(Exception): ...

    @staticmethod
    def resolve(domain, rtype):
        return ["10 mail." + domain + "."] if rtype == "MX" else ["1.2.3.4"]


def test_find_people_creates_leads_with_contacts_and_emails(monkeypatch):
    import prospector.enrich as enrich
    monkeypatch.setitem(__import__("sys").modules, "dns.resolver", _NoMX)
    monkeypatch.setattr(enrich, "verify_email", lambda e: "verified" if e else "unknown")

    conn = db.init_db(":memory:")
    icp = icp_mod.default_icp(titles=["CMO"], geos=["Saudi Arabia"])
    icp_id = db.create_icp(conn, icp) if hasattr(db, "create_icp") else None

    def people_search(query, *, limit=10, time_range=None, language=None):
        # query carries the ICP -> return CMO profiles; else (website lookup) a domain
        if "linkedin.com/in" in query:
            return [{
                "url": "https://sa.linkedin.com/in/ahmed",
                "title": "Ahmed Al-Rashid - Chief Marketing Officer - ACME Holding | LinkedIn",
                "description": "CMO at ACME Holding. Riyadh, Saudi Arabia.",
            }]
        return [{"url": "https://acme-holding.com/", "title": "ACME Holding Official"}]

    stats = people.find_people(conn, icp, icp_id, search_fn=people_search,
                               fetch_fn=lambda u: "", limit=10)
    assert stats["found"] >= 1
    assert stats["leads_created"] >= 1

    # The person became a company + contact + scored lead.
    companies = conn.execute("SELECT * FROM companies").fetchall()
    assert any("acme" in (c["name"] or "").lower() for c in companies)
    contacts = conn.execute("SELECT * FROM contacts").fetchall()
    assert any(ct["name"] == "Ahmed Al-Rashid" for ct in contacts)
    ahmed = next(ct for ct in contacts if ct["name"] == "Ahmed Al-Rashid")
    assert ahmed["email"] and "acme-holding.com" in ahmed["email"]
    assert ahmed["title"] and "marketing" in ahmed["title"].lower()
    leads = conn.execute("SELECT * FROM leads").fetchall()
    assert len(leads) >= 1


def test_find_people_no_company_still_no_crash_no_fabrication(monkeypatch):
    conn = db.init_db(":memory:")
    icp = icp_mod.default_icp(titles=["CMO"])

    def search_fn(query, *, limit=10, time_range=None, language=None):
        if "linkedin.com/in" in query:
            return [{"url": "https://x.linkedin.com/in/jane",
                     "title": "Jane Smith - Marketing Director | LinkedIn",
                     "description": "Marketing Director. Dubai."}]
        return []  # no website resolvable

    stats = people.find_people(conn, icp, None, search_fn=search_fn,
                               fetch_fn=lambda u: "", limit=10)
    # Jane has no extractable company -> she is skipped, nothing fabricated.
    assert stats["found"] == 0
    assert conn.execute("SELECT COUNT(*) c FROM contacts").fetchone()["c"] == 0
