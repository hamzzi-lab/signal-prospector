"""Regression tests for confirmed adversarial-review findings in the offline
heuristic fallbacks of the signal detectors.

These guard four "never fabricate" hardening fixes. They are pure-heuristic and
fully offline (no network, no LLM, no monkeypatching of the LLM path needed):

FIX A funding.extract_company  -- reject idioms / collective-plural categories
                                  and strip leading subordinate clauses.
FIX B news._extract_from_text  -- trim relative-clause tails; reject number-led
                                  and collective-plural listicle headlines.
FIX C jobchange._heuristic     -- only a REAL date pattern sets signal_date; a
                                  bare year yields None (no fuzzy fabrication).
FIX D social._is_org_like      -- a single bare token (first name / handle) is
                                  not a company unless it carries an org signal.
"""

from __future__ import annotations

import pytest

from prospector.signals import funding, jobchange, news, social


# ---------------------------------------------------------------------------
# FIX A -- funding never fabricates a company from a category / leading clause
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("title", [
    "Saudi startups raise $5M",          # collective plural, no proper noun
    "Saudi startups raises $5M",          # same, singular-verb variant
    "GCC developers raise capital",       # geo + collective plural
    "Several companies secured funding",  # quantifier + collective plural
    "Investors raised concerns",          # collective plural subject
])
def test_funding_rejects_collective_plural(title):
    assert funding.extract_company(title) is None


def test_funding_strips_leading_subordinate_clause():
    # The head noun phrase closest to the verb is the company, not the clause.
    assert (
        funding.extract_company("As Saudi proptech booms, Acme Proptech raises $5M")
        == "Acme Proptech"
    )
    assert (
        funding.extract_company("While markets dip, ACME raises $3M") == "ACME"
    )


@pytest.mark.parametrize("title,expected", [
    # Real companies must still extract cleanly (no over-rejection).
    ("Acme Proptech raises $20M Series A to expand in Riyadh", "Acme Proptech"),
    ("Zenith Living secures $5M to scale real estate platform", "Zenith Living"),
    ("Foo Bar lands major investment from PIF", "Foo Bar"),
    ("Breaking: NeoBuild bags $8M seed", "NeoBuild"),
])
def test_funding_still_extracts_real_companies(title, expected):
    assert funding.extract_company(title) == expected


# ---------------------------------------------------------------------------
# FIX B -- news never fabricates a company from a listicle / collective headline
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("title", [
    "5 Saudi developers to watch",          # number-led listicle, no real verb
    "5 Saudi developers launches projects",  # number-led, collective plural
    "7 startups that opens offices",         # number-led + relative-clause tail
    "Saudi developers launches projects",    # collective plural, no proper noun
    "Top firms announce expansion plans",    # collective plural head
])
def test_news_rejects_listicle_and_collective(title):
    assert news.extract_company_news(title) is None


@pytest.mark.parametrize("title,expected", [
    # Real companies (including a digit-led brand) must still extract.
    ("Acme Robotics launches new warehouse", "Acme Robotics"),
    ("Saudi Telecom Company announces partnership", "Saudi Telecom Company"),
    ("Globex Holdings announces record quarterly results", "Globex Holdings"),
    ("3M launches new product", "3M"),
])
def test_news_still_extracts_real_companies(title, expected):
    assert news.extract_company_news(title) == expected


# ---------------------------------------------------------------------------
# FIX C -- jobchange heuristic only dates from a REAL date pattern
# ---------------------------------------------------------------------------
def test_jobchange_bare_year_yields_no_date():
    h = jobchange._heuristic({
        "url": "https://news/x",
        "title": "Globex Properties names Omar Khan as CEO in 2026",
        "description": "",
    })
    assert h is not None
    assert h["company"] == "Globex Properties"
    # A lone year must NOT be turned into 2026-01-01 by the fuzzy parser.
    assert h["date"] is None


def test_jobchange_real_date_is_parsed():
    h = jobchange._heuristic({
        "url": "https://news/y",
        "title": "Globex Properties names Omar Khan as Chief Financial Officer",
        "description": "The appointment was confirmed on 12 May 2026 in Riyadh.",
    })
    assert h is not None
    assert h["date"] == "2026-05-12"


def test_jobchange_iso_and_month_year_dates():
    iso = jobchange._heuristic({
        "url": "https://news/z",
        "title": "Acme Robotics names Jane Smith as Chief Marketing Officer",
        "description": "Announced 2026-05-20.",
    })
    assert iso["date"] == "2026-05-20"
    # Month-year (no day) is still a real, non-fabricated dateline.
    my = jobchange._heuristic({
        "url": "https://news/w",
        "title": "Acme Robotics names Jane Smith as Chief Marketing Officer",
        "description": "The move was reported in May 2026.",
    })
    assert my["date"] == "2026-05-01"


# ---------------------------------------------------------------------------
# FIX D -- social single-token author is not org-like without an org signal
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("author", ["Khalid", "@khalid", "jane", "Maryam"])
def test_social_single_token_name_not_org(author):
    assert social._is_org_like(author) is False


@pytest.mark.parametrize("author", [
    "Acme Group", "ROSHN Group", "Emaar Properties", "Riyad Bank",
    "Vision Capital", "Globex Holdings", "Initech LLC",
])
def test_social_org_signal_is_org(author):
    assert social._is_org_like(author) is True


def test_social_person_name_stays_person_not_company():
    # A two-word personal name is never mistaken for a company.
    assert social._is_org_like("Jane Smith") is False
    assert social._looks_like_person("Jane Smith") is True
