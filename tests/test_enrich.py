"""Offline tests for prospector.enrich.

No live network, no live LLM. dns.resolver is monkeypatched to simulate MX
present / absent / NXDOMAIN, and search_fn / fetch_fn are fakes returning canned
data. The DB is an in-memory sqlite via prospector.db.init_db(":memory:").
"""

from __future__ import annotations

import sys
import types

import pytest

from prospector import db, enrich, icp as icp_mod


# ---------------------------------------------------------------------------
# Fake dnspython exceptions + resolver (installed as a fake dns.resolver module)
# ---------------------------------------------------------------------------

class _NXDOMAIN(Exception):
    pass


class _NoAnswer(Exception):
    pass


class _NoNameservers(Exception):
    pass


def _make_fake_dns(behaviour: dict):
    """Build a fake dns.resolver module.

    behaviour maps a record type ("MX"/"A") to either a list (answers) or an
    exception class to raise.
    """
    mod = types.ModuleType("dns.resolver")
    mod.NXDOMAIN = _NXDOMAIN
    mod.NoAnswer = _NoAnswer
    mod.NoNameservers = _NoNameservers

    def resolve(domain, rtype):
        result = behaviour.get(rtype)
        if isinstance(result, type) and issubclass(result, Exception):
            raise result(f"simulated {result.__name__} for {domain}/{rtype}")
        if result is None:
            raise _NoAnswer(f"no {rtype} for {domain}")
        return result

    mod.resolve = resolve
    return mod


@pytest.fixture
def install_dns(monkeypatch):
    """Return an installer that patches sys.modules['dns.resolver']."""
    def _install(behaviour):
        fake = _make_fake_dns(behaviour)
        # enrich.verify_email does `import dns.resolver`; patch both the package
        # attribute and the submodule entry so the import resolves to the fake.
        dns_pkg = types.ModuleType("dns")
        dns_pkg.resolver = fake
        monkeypatch.setitem(sys.modules, "dns", dns_pkg)
        monkeypatch.setitem(sys.modules, "dns.resolver", fake)
        return fake
    return _install


# ---------------------------------------------------------------------------
# guess_emails / extract_domain (pure functions)
# ---------------------------------------------------------------------------

def test_guess_emails_patterns():
    emails = enrich.guess_emails("Ahmed Al-Rashid", "example.com")
    # al- prefix stripped from last name for the local part.
    assert "ahmed.rashid@example.com" in emails
    assert "ahmed@example.com" in emails
    assert "arashid@example.com" in emails       # {f}{last}
    assert "ahmedr@example.com" in emails        # {first}{l}
    assert "ahmed_rashid@example.com" in emails
    assert "rashid@example.com" in emails
    # most-likely pattern is first.dot.last
    assert emails[0] == "ahmed.rashid@example.com"


def test_guess_emails_handles_honorific_and_short_names():
    assert enrich.guess_emails("Dr. Sara Mansour", "acme.com")[0] == "sara.mansour@acme.com"
    # single token -> cannot guess
    assert enrich.guess_emails("Madonna", "acme.com") == []
    # missing domain or name -> empty
    assert enrich.guess_emails("Sara Mansour", "") == []
    assert enrich.guess_emails("", "acme.com") == []


def test_pick_best_email():
    assert enrich.pick_best_email("Sara Mansour", "acme.com") == "sara.mansour@acme.com"
    assert enrich.pick_best_email("Madonna", "acme.com") is None


def test_guess_emails_truncated_linkedin_surname():
    """LinkedIn truncates non-connection surnames to an initial ('Bisrat D.').
    {first}.{last} would yield 'bisrat.d.@domain' (RFC-invalid: dot before @).
    Fall back to {first}@domain only; never emit a malformed local part."""
    emails = enrich.guess_emails("Bisrat D.", "trubuild.io")
    assert emails == ["bisrat@trubuild.io"]
    # No candidate may end in a dot or contain a double dot.
    for e in enrich.guess_emails("Mohannad A.", "acme.com"):
        local = e.split("@")[0]
        assert not local.endswith(".") and ".." not in local
    # pick_best_email never returns a malformed address.
    assert enrich.pick_best_email("Sara K.", "acme.com") == "sara@acme.com"


def test_verify_email_rejects_malformed_local_part(install_dns):
    """A guessed address with a malformed local part (dot before @) must never
    be reported 'verified' even when the domain has MX."""
    install_dns({"MX": ["10 mail.acme.com."]})
    assert enrich.verify_email("bisrat.d.@acme.com") == "guessed"
    assert enrich.verify_email(".sara@acme.com") == "guessed"
    assert enrich.verify_email("sara..mansour@acme.com") == "guessed"


def test_extract_domain():
    assert enrich.extract_domain("https://www.example.com/en") == "example.com"
    assert enrich.extract_domain("acme.com") == "acme.com"
    assert enrich.extract_domain("http://sub.example.co.uk/path") == "sub.example.co.uk"
    # aggregator / social hosts are rejected
    assert enrich.extract_domain("https://bayut.com/company/x") is None
    assert enrich.extract_domain("https://www.linkedin.com/company/acme") is None
    # search-engine wrappers are never a company's mail domain
    assert enrich.extract_domain("https://news.google.com/rss/articles/ABC123") is None
    assert enrich.extract_domain("https://www.google.com/url?q=x") is None
    assert enrich.extract_domain("") is None
    assert enrich.extract_domain(None) is None
    # Website-builder / SaaS-platform hosts are never a company's own mail
    # domain (they would yield a confidently-wrong email at the platform).
    assert enrich.extract_domain("https://rafal.re-platform.io") is None
    assert enrich.extract_domain("https://roshn.wordpress.com") is None
    assert enrich.extract_domain("https://emaar.godaddysites.com") is None
    assert enrich.extract_domain("https://neom.wixsite.com/site") is None
    assert enrich.extract_domain("https://diriyah.business.site") is None


# ---------------------------------------------------------------------------
# verify_email (MX present / absent / NXDOMAIN / error)
# ---------------------------------------------------------------------------

def test_email_status_label_is_honest():
    # A waterfall email is always a PATTERN GUESS; "verified" only ever meant the
    # domain has MX. The human label must not claim the mailbox is verified.
    verified = enrich.email_status_label("verified")
    assert "verified" not in verified.lower()
    assert "domain" in verified.lower() and "guess" in verified.lower()
    assert enrich.email_status_label("risky")
    assert enrich.email_status_label("invalid")
    assert enrich.email_status_label("guessed")
    assert enrich.email_status_label(None) == enrich.email_status_label("unknown")
    # an unmapped status passes through unchanged (never crash)
    assert enrich.email_status_label("weird") == "weird"


def test_verify_email_mx_present(install_dns):
    install_dns({"MX": ["10 mail.acme.com."]})
    assert enrich.verify_email("sara@acme.com") == "verified"


def test_verify_email_no_mx_but_resolves(install_dns):
    # No MX answer, but the domain has an A record -> risky.
    install_dns({"MX": _NoAnswer, "A": ["1.2.3.4"]})
    assert enrich.verify_email("sara@acme.com") == "risky"


def test_verify_email_nxdomain(install_dns):
    install_dns({"MX": _NXDOMAIN})
    assert enrich.verify_email("sara@nope.invalid") == "invalid"


def test_verify_email_no_mx_and_no_a(install_dns):
    install_dns({"MX": _NoAnswer, "A": _NoAnswer})
    assert enrich.verify_email("sara@acme.com") == "guessed"


def test_verify_email_bad_input(install_dns):
    install_dns({"MX": ["10 mail.acme.com."]})
    assert enrich.verify_email("") == "guessed"
    assert enrich.verify_email("not-an-email") == "guessed"
    assert enrich.verify_email(None) == "guessed"


# ---------------------------------------------------------------------------
# extract_people_from_text
# ---------------------------------------------------------------------------

def test_extract_people_from_text():
    text = (
        "Our Leadership\n"
        "Ahmed Al-Rashid - Chief Executive Officer\n"
        "Sara Mansour, Managing Director\n"
        "Some unrelated paragraph about real estate development.\n"
        "Khalid Otaibi\n"
        "Head of Investments\n"
    )
    people = enrich.extract_people_from_text(text)
    names = {p["name"] for p in people}
    assert "Ahmed Al-Rashid" in names
    assert "Sara Mansour" in names
    assert "Khalid Otaibi" in names
    # the "real estate development" line is filtered as a non-name
    assert all("development" not in p["name"].lower() for p in people)


# ---------------------------------------------------------------------------
# enrich_company end to end (offline)
# ---------------------------------------------------------------------------

def _fake_search_fn(linkedin_url="https://www.linkedin.com/in/ahmed-al-rashid?trk=x"):
    def search_fn(query, *, limit=10, time_range=None, language=None):
        return [
            {
                "url": linkedin_url,
                "title": "Ahmed Al-Rashid - CEO - ACME Holding | LinkedIn",
                "description": "CEO at ACME Holding. Riyadh.",
            },
            {
                "url": "https://example.com/not-linkedin",
                "title": "Acme news article",
                "description": "irrelevant",
            },
        ]
    return search_fn


def _fake_fetch_fn():
    team_page = (
        "About Acme\n"
        "Sara Mansour - Managing Director\n"
        "Khalid Otaibi - Chief Financial Officer\n"
    )

    def fetch_fn(url):
        # homepage advertises an /about path; the /about page returns the team
        if url.rstrip("/").endswith("acme.com"):
            return "Welcome to Acme. See our /about page for the team. " * 10
        if url.endswith("/about"):
            return team_page + ("padding line to exceed two hundred chars. " * 6)
        return ""
    return fetch_fn


def test_enrich_company_inserts_contacts(install_dns):
    install_dns({"MX": ["10 mail.acme.com."]})
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "ACME Holding", "website": "https://acme.com",
                                   "domain": "acme.com", "hq_geo": "Riyadh"})
    company = db.get_company(conn, cid)
    icp = icp_mod.default_icp(titles=["CEO"], geos=["Riyadh"])

    contacts = enrich.enrich_company(
        conn, company, icp, search_fn=_fake_search_fn(), fetch_fn=_fake_fetch_fn()
    )

    assert contacts, "expected at least one contact"
    assert len(contacts) <= 3
    # CEO (ICP title) should be ranked first
    assert contacts[0]["title"].lower().startswith("ceo") or "ceo" in contacts[0]["title"].lower()

    # Contacts were persisted with guessed email + verified MX status.
    stored = db.get_contacts(conn, cid)
    assert stored, "contacts should be inserted in the DB"
    by_name = {c["name"]: c for c in stored}
    assert "Ahmed Al-Rashid" in by_name
    ceo = by_name["Ahmed Al-Rashid"]
    assert ceo["email"] == "ahmed.rashid@acme.com"
    assert ceo["email_status"] == "verified"
    assert ceo["seniority"] == "c_suite"
    assert ceo["linkedin_url"] == "https://www.linkedin.com/in/ahmed-al-rashid"  # tracking stripped


def test_enrich_company_resolves_website_for_websiteless_company(install_dns):
    """A signal-sourced company with no website must still get an email in the
    PRIMARY pass: enrich_company resolves its site (injected, grounded) before
    guessing, instead of leaving email='unknown' until the nightly re-enrich."""
    install_dns({"MX": ["10 mail.acme.com."]})
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "ACME Holding", "source": "searxng:news"})
    company = db.get_company(conn, cid)

    def resolve_website_fn(name):
        return "https://acme.com" if "acme" in name.lower() else None

    contacts = enrich.enrich_company(
        conn, company, icp_mod.default_icp(titles=["CEO"]),
        search_fn=_fake_search_fn(), fetch_fn=_fake_fetch_fn(),
        resolve_website_fn=resolve_website_fn,
    )
    assert contacts
    ceo = next(c for c in db.get_contacts(conn, cid) if c["name"] == "Ahmed Al-Rashid")
    assert ceo["email"] == "ahmed.rashid@acme.com"
    assert ceo["email_status"] == "verified"
    assert "acme.com" in (db.get_company(conn, cid)["website"] or "")


def test_enrich_company_without_resolver_never_fabricates(install_dns):
    """Backward-compat: with no resolver and no website, contacts are still found
    but carry no fabricated email."""
    install_dns({"MX": ["10 mail.acme.com."]})
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "ACME Holding", "source": "searxng:news"})
    company = db.get_company(conn, cid)
    contacts = enrich.enrich_company(
        conn, company, icp_mod.default_icp(titles=["CEO"]),
        search_fn=_fake_search_fn(), fetch_fn=_fake_fetch_fn(),
    )
    assert contacts
    ceo = next(c for c in db.get_contacts(conn, cid) if c["name"] == "Ahmed Al-Rashid")
    assert ceo["email"] is None
    assert ceo["email_status"] == "unknown"


def test_enrich_company_dry_run_does_not_insert(install_dns):
    install_dns({"MX": ["10 mail.acme.com."]})
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "ACME Holding", "website": "https://acme.com",
                                   "domain": "acme.com"})
    company = db.get_company(conn, cid)
    icp = icp_mod.default_icp()

    contacts = enrich.enrich_company(
        conn, company, icp, search_fn=_fake_search_fn(), fetch_fn=_fake_fetch_fn(),
        dry_run=True,
    )
    assert contacts
    assert db.get_contacts(conn, cid) == []


def test_enrich_company_no_results_returns_empty(install_dns):
    install_dns({"MX": ["10 mail.acme.com."]})
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "Ghost Co", "website": ""})
    company = db.get_company(conn, cid)

    def empty_search(query, *, limit=10, time_range=None, language=None):
        return []

    contacts = enrich.enrich_company(
        conn, company, icp_mod.default_icp(), search_fn=empty_search,
        fetch_fn=lambda url: "",
    )
    assert contacts == []
    assert db.get_contacts(conn, cid) == []


# ---------------------------------------------------------------------------
# run_enrichment pipeline
# ---------------------------------------------------------------------------

def test_run_enrichment_only_companies_without_contacts(install_dns):
    install_dns({"MX": ["10 mail.acme.com."]})
    conn = db.init_db(":memory:")
    needs = db.upsert_company(conn, {"name": "ACME Holding", "website": "https://acme.com",
                                     "domain": "acme.com"})
    # A company that already has a contact must be skipped.
    has = db.upsert_company(conn, {"name": "Filled Co", "website": "https://filled.com",
                                   "domain": "filled.com"})
    db.upsert_contact(conn, {"company_id": has, "name": "Existing Person", "title": "CEO"})

    stats = enrich.run_enrichment(
        conn, icp_mod.default_icp(titles=["CEO"]),
        search_fn=_fake_search_fn(), fetch_fn=_fake_fetch_fn(), limit=10,
    )

    assert stats["processed"] == 1          # only the company without contacts
    assert stats["enriched"] == 1
    assert stats["contacts_found"] >= 1
    # the already-filled company kept just its one original contact
    assert len(db.get_contacts(conn, has)) == 1


def test_re_enrich_contacts_resolves_website_then_email(install_dns):
    # A people-first contact whose company had no resolvable website (email stayed
    # 'unknown'). On retry the website resolves -> a real email is guessed + MX-ok.
    install_dns({"MX": ["10 mail.kinan.example."]})
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "Kinan", "source": "people_search"})  # no website
    db.upsert_contact(conn, {"company_id": cid, "name": "Rami Tayyib",
                             "title": "Marketing Director", "email": None,
                             "email_status": "unknown", "source": "people_search"})

    def resolve_website_fn(name):
        return "https://www.kinan.example" if name == "Kinan" else None

    stats = enrich.re_enrich_contacts(
        conn, search_fn=lambda *a, **k: [], fetch_fn=lambda u: "",
        resolve_website_fn=resolve_website_fn, limit=50,
    )
    assert stats["processed"] >= 1
    assert stats["emails_found"] >= 1
    ct = db.get_contacts(conn, cid)[0]
    assert ct["email"] == "rami.tayyib@kinan.example"
    assert ct["email_status"] == "verified"
    # the resolved website was persisted on the company
    assert "kinan.example" in (db.get_company(conn, cid)["website"] or "")


def test_re_enrich_contacts_skips_already_verified(install_dns):
    install_dns({"MX": ["10 mail.acme.com."]})
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "Acme", "website": "https://acme.com",
                                   "domain": "acme.com"})
    db.upsert_contact(conn, {"company_id": cid, "name": "Dana Lee", "title": "CEO",
                             "email": "dana@acme.com", "email_status": "verified"})
    stats = enrich.re_enrich_contacts(conn, search_fn=lambda *a, **k: [],
                                      resolve_website_fn=lambda n: None)
    # already-verified contact is not in the work set
    assert stats["processed"] == 0
    assert db.get_contacts(conn, cid)[0]["email"] == "dana@acme.com"


def test_re_enrich_contacts_no_domain_never_fabricates(install_dns):
    install_dns({})  # no DNS records
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "Ghost Co", "source": "people_search"})
    db.upsert_contact(conn, {"company_id": cid, "name": "No One", "title": "CTO",
                             "email": None, "email_status": "unknown"})
    stats = enrich.re_enrich_contacts(conn, search_fn=lambda *a, **k: [],
                                      resolve_website_fn=lambda n: None)  # cannot resolve
    assert stats["processed"] == 1
    assert stats["emails_found"] == 0
    assert db.get_contacts(conn, cid)[0]["email"] in (None, "")  # never invented


def test_run_enrichment_explicit_company_ids(install_dns):
    install_dns({"MX": ["10 mail.acme.com."]})
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "ACME Holding", "website": "https://acme.com",
                                   "domain": "acme.com"})
    stats = enrich.run_enrichment(
        conn, icp_mod.default_icp(), search_fn=_fake_search_fn(),
        fetch_fn=_fake_fetch_fn(), company_ids=[cid],
    )
    assert stats["processed"] == 1
    assert stats["enriched"] == 1
    assert db.get_contacts(conn, cid)


# ---------------------------------------------------------------------------
# Company-grounding guard (people-finding precision)
#
# Fixtures below are the REAL, verbatim SearXNG snippets captured live for the
# query '"ROSHN" CEO OR "Managing Director" OR founder site:linkedin.com/in'.
# Two of the six profiles do NOT currently work at ROSHN and must be dropped so
# the email waterfall never guesses an address at the wrong company's domain:
#   - Michael Turner: "Former Roshn GCEO", now Founder of Northwind Advisory (past employer)
#   - Roshn Kader: a person *named* Roshn, Chief of Staff at Northgate (name collision)
# The four genuine ROSHN people (incl. Omar Haddad, Acting Group CEO via a dual
# PIF role) must survive.
# ---------------------------------------------------------------------------

# (extracted_name, raw_title, raw_description, should_be_kept)
_ROSHN_SNIPPETS = [
    ("Michael Turner",
     "Michael Turner - Forbes recognised global leader in real estate ...",
     "Founder. Northwind Advisory · Globally recognised Real Estate Leader. Former "
     "Roshn GCEO · EVIQ. Board Member · ROSHN l روشن. Group Chief Executive Offi",
     False),
    ("Alan Pierce",
     "‏Alan Pierce‏ - ‏ROSHN l روشن‏ | LinkedIn",
     "As a transformative C-level Real Estate Executive, I bring almost 30 years "
     "· الخبرة: ‏ROSHN l روشن‏ · التعليم: Georgetown University ...",
     True),
    ("Nadia Karim",
     "Nadia Karim‏ | Corporate Finance & Strategy | Real Estate Development",
     "Nadia Karim. Chief Financial Officer @ ROSHN | Corporate Finance & "
     "Strategy | Real Estate Development | Treasury & Governance. ROSHN l روشن Old ...",
     True),
    ("Omar Haddad",
     "Omar Haddad‏ - ‏Senior Director, PIF - LinkedIn",
     "Senior Director, PIF & Acting Group CEO, ROSHN Group. Public Investment Fund "
     "(PIF). Supporting Saudi Arabia's real estate .",
     True),
    ("Roshn Kader",
     "Roshn Kader - Chief of Staff | LinkedIn",
     "Roshn Kader. Chief of Staff. Northgate University. Washington, "
     "District of Columbia, United States.",
     False),
    ("Peter Hallow",
     "‏Peter Hallow‏ - ‏Executive Director - Sales - ROSHN‏ | LinkedIn",
     "Executive Director - Sales - ROSHN‏ · ‏Head of Development Sales. Skilled "
     "in Negotiation, Sales, Customer Relationship Management (CRM), ...",
     True),
]


def test_employer_relation_grounds_each_snippet_to_current_company():
    for name, title, desc, keep in _ROSHN_SNIPPETS:
        rel = enrich._employer_relation("ROSHN", name, title, desc)
        kept = rel not in enrich._DROP_RELATIONS
        assert kept == keep, f"{name}: relation={rel!r} expected keep={keep}"


def test_employer_relation_no_target_does_not_block():
    # An empty / token-less target must never drop a candidate.
    assert enrich._employer_relation("", "Jane Doe", "Jane Doe - CEO", "CEO") \
        not in enrich._DROP_RELATIONS


# Generality: the guard is not ROSHN-specific. Common current-employee snippet
# shapes are kept; a different-company exec who only *previously* touched the
# target is dropped (would otherwise be emailed at the target's domain).
_GENERIC_CASES = [
    ("Emaar", "Mohamed Alabbar",
     "Mohamed Alabbar - Founder & Managing Director - Emaar | LinkedIn",
     "Founder of Emaar Properties, Dubai.", True),                 # company in title
    ("Emaar", "Sara Khan",
     "Sara Khan - Marketing Lead",
     "Marketing at Emaar Properties, Dubai.", True),               # 'at <company>'
    ("Emaar", "Bob Jones",
     "Bob Jones - CEO - Damac | LinkedIn",
     "CEO at Damac. Previously worked with Emaar on a project.", False),  # past only
    ("Diriyah Company", "Lina Said",
     "Lina Said - Chief Marketing Officer - Diriyah Company | LinkedIn",
     "CMO at Diriyah Company, Riyadh.", True),                     # multi-word name
    # 'Former <role> at <Company>' is the STANDARD LinkedIn headline for a
    # departed exec: the bare company token and the 'at <Company>' both live
    # inside the former phrase and must NOT register as current.
    ("ROSHN", "Ahmed Khan",
     "Ahmed Khan - Former CEO at ROSHN | LinkedIn",
     "Now CEO at NEOM.", False),                                   # former-at-company in title
    ("ROSHN", "Layla Noor",
     "Layla Noor - Ex-ROSHN executive | LinkedIn",
     "Currently advising startups.", False),                       # ex-<company> in title
    ("ROSHN", "Omar Said",
     "Omar Said - Former ROSHN CEO - Acme | LinkedIn",
     "CEO at Acme.", False),                                       # former <company> <role>
    # A former mention of a DIFFERENT company must NOT drop a genuine current.
    ("NEOM", "Dana West",
     "Dana West - CEO at NEOM. Former CEO at ROSHN | LinkedIn",
     "Leading NEOM.", True),                                       # current despite a former elsewhere
]


@pytest.mark.parametrize("company,name,title,desc,keep", _GENERIC_CASES)
def test_employer_relation_generalises_beyond_roshn(company, name, title, desc, keep):
    rel = enrich._employer_relation(company, name, title, desc)
    assert (rel not in enrich._DROP_RELATIONS) == keep, f"relation={rel!r}"


# ---------------------------------------------------------------------------
# Title extraction: full C-suite, not just CEO/COO (PF.2)
# ---------------------------------------------------------------------------

def test_csuite_titles_are_recognised():
    # CFO/CTO/CMO/CHRO and "Chief X Officer" forms must be decision-maker titles.
    for t in ["CFO", "CTO", "CMO", "CHRO", "Chief Financial Officer",
              "Chief Marketing Officer", "Chief Technology Officer"]:
        assert enrich.TITLE_PATTERN.search(t), f"{t} not recognised as a title"


def test_search_linkedin_leaders_parses_csuite_title_from_description():
    results = [{
        "url": "https://sa.linkedin.com/in/karim",
        "title": "Nadia Karim | Corporate Finance & Strategy | Real Estate Development",
        "description": "Nadia Karim. Chief Financial Officer @ ROSHN | Corporate "
                       "Finance & Strategy | Treasury & Governance.",
    }]

    def search_fn(query, *, limit=10, time_range=None, language=None):
        return results

    contacts = enrich.search_linkedin_leaders(
        "ROSHN", "Saudi Arabia", search_fn=search_fn, limit=5
    )
    assert contacts
    title = contacts[0]["title"]
    assert "Chief Financial Officer" in title, f"got {title!r}"
    # The '@ ROSHN ...' company suffix must be stripped from the title.
    assert "@" not in title and "roshn" not in title.lower(), f"got {title!r}"


def test_search_linkedin_leaders_accepts_gnews_wrapped(monkeypatch):
    # When SearXNG is throttled the search returns LinkedIn leaders behind a
    # news.google.com/rss wrapper. The company-first finder must accept them
    # (and unwrap the real profile URL), else it finds no leaders when SearXNG
    # is down -- the same gap fixed in prospector.people for people-first.
    monkeypatch.setattr(enrich.scrape, "resolve_gnews_url",
                        lambda u: "https://sa.linkedin.com/in/nadia-karim")

    results = [{
        "url": "https://news.google.com/rss/articles/CBMiABC",
        "title": "Nadia Karim - Chief Financial Officer - ROSHN | LinkedIn",
        "description": "CFO at ROSHN. Riyadh.",
    }]

    def search_fn(query, *, limit=10, time_range=None, language=None):
        return results

    contacts = enrich.search_linkedin_leaders(
        "ROSHN", "Saudi Arabia", search_fn=search_fn, limit=5
    )
    assert contacts, "GNews-wrapped LinkedIn leaders must not be dropped"
    assert contacts[0]["name"] == "Nadia Karim"
    assert "linkedin.com/in/" in contacts[0]["linkedin_url"]  # wrapper unwrapped
    assert "news.google.com" not in contacts[0]["linkedin_url"]


def test_search_linkedin_leaders_drops_former_and_name_collision():
    results = [
        {"url": f"https://sa.linkedin.com/in/person-{i}", "title": title,
         "description": desc}
        for i, (name, title, desc, keep) in enumerate(_ROSHN_SNIPPETS)
    ]

    def search_fn(query, *, limit=10, time_range=None, language=None):
        return results

    contacts = enrich.search_linkedin_leaders(
        "ROSHN", "Saudi Arabia", search_fn=search_fn, limit=10
    )
    names = {c["name"].lower() for c in contacts}
    assert "michael turner" not in names, "former employer must be dropped"
    assert "roshn kader" not in names, "name-collision (different employer) must be dropped"
    # Genuine ROSHN people still come through.
    assert names & {"alan pierce", "nadia karim", "omar haddad",
                    "peter hallow"}
