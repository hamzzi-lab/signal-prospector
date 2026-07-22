"""Regression tests for the exclusion-matching hardening in prospector/icp.py.

Confirmed review finding: exclude_keywords were substring-matched against the
company NAME, wrongly disqualifying legit leads (a real-estate firm whose brand
contains "Consulting", or an exclude term "it" hitting "Capital" mid-word).

The fix:
  (a) exclude_keywords are checked ONLY against firmographic text
      (industry + description + website), never the company name;
  (b) matching is on whole-word boundaries, case-insensitive, not raw substring.

These tests must pass alongside the existing suite without modifying it.
"""

from prospector import icp as icp_mod
from prospector.icp import default_icp, match_company, score_lead


def _icp(**over):
    return default_icp("test", **over)


# ---------------------------------------------------------------------------
# (a) name-only exclude term must NOT disqualify
# ---------------------------------------------------------------------------

def test_name_contains_exclude_term_but_firmographics_do_not_is_not_excluded():
    """A real-estate firm literally named '... Consulting' is a legit lead."""
    company = {
        "name": "Riyadh Consulting Real Estate",
        "industry": "real estate",
        "description": "Off-plan residential developer in Riyadh.",
        "website": "https://riyadhre.example",
    }
    icp = _icp(exclude_keywords=["consulting"])
    fit, reasons, excluded = match_company(company, icp)
    assert excluded is False
    assert not any(r.startswith("excluded:") for r in reasons)


def test_name_only_exclude_still_scores_on_other_axes():
    company = {
        "name": "Acme Consulting Properties",
        "industry": "real estate",
        "description": "Riyadh developer",
        "hq_geo": "Saudi Arabia",
    }
    icp = _icp(exclude_keywords=["consulting"], industries=["real estate"],
               geos=["Saudi Arabia"])
    fit, reasons, excluded = match_company(company, icp)
    assert excluded is False
    # positive firmographic matches still surface
    assert any(r.startswith("industry:") for r in reasons)
    assert any(r.startswith("geo:") for r in reasons)
    assert fit > 0.0


# ---------------------------------------------------------------------------
# (b) a real exclusion in the DESCRIPTION (whole word) DOES disqualify
# ---------------------------------------------------------------------------

def test_description_contains_exclude_whole_word_is_excluded():
    company = {
        "name": "Acme Real Estate",
        "industry": "real estate",
        "description": "We are a recruitment and staffing consulting agency.",
        "website": "https://acme.example",
    }
    icp = _icp(exclude_keywords=["consulting"])
    fit, reasons, excluded = match_company(company, icp)
    assert excluded is True
    assert fit == 0.0
    assert reasons and reasons[0].startswith("excluded:")
    assert "consulting" in reasons[0]


def test_industry_contains_exclude_whole_word_is_excluded():
    company = {
        "name": "Generic Brand",
        "industry": "Staffing and recruiting",
        "description": "people ops",
    }
    icp = _icp(exclude_keywords=["staffing"])
    fit, reasons, excluded = match_company(company, icp)
    assert excluded is True
    assert fit == 0.0


def test_website_contains_exclude_whole_word_is_excluded():
    company = {
        "name": "Generic Brand",
        "industry": "services",
        "website": "https://example.com/agency",
    }
    icp = _icp(exclude_keywords=["agency"])
    _, reasons, excluded = match_company(company, icp)
    assert excluded is True
    assert reasons[0].startswith("excluded:")


# ---------------------------------------------------------------------------
# (b) mid-word substring must NOT disqualify (word boundary)
# ---------------------------------------------------------------------------

def test_midword_substring_does_not_exclude():
    """Exclude term 'it' must not hit 'Capital' (mid-word) in firmographics."""
    company = {
        "name": "Generic Brand",
        "industry": "Capital markets and real estate",
        "description": "Capital deployment for residential projects.",
    }
    icp = _icp(exclude_keywords=["it"])
    _, reasons, excluded = match_company(company, icp)
    assert excluded is False
    assert not any(r.startswith("excluded:") for r in reasons)


def test_midword_substring_does_not_exclude_in_name_either():
    company = {
        "name": "Capital Trust",
        "industry": "real estate",
        "description": "Off-plan in Riyadh",
    }
    icp = _icp(exclude_keywords=["it"])
    _, _, excluded = match_company(company, icp)
    assert excluded is False


def test_exclude_term_as_whole_word_in_description_still_fires():
    """Sanity: when 'it' appears as a standalone word it DOES exclude."""
    company = {
        "name": "Generic Brand",
        "industry": "technology",
        "description": "We sell IT services to enterprises.",
    }
    icp = _icp(exclude_keywords=["it"])
    _, _, excluded = match_company(company, icp)
    assert excluded is True


# ---------------------------------------------------------------------------
# case-insensitivity preserved
# ---------------------------------------------------------------------------

def test_exclude_is_case_insensitive():
    company = {
        "name": "Generic",
        "industry": "Recruitment",
        "description": "STAFFING firm",
    }
    icp = _icp(exclude_keywords=["staffing"])
    _, _, excluded = match_company(company, icp)
    assert excluded is True


# ---------------------------------------------------------------------------
# end-to-end through score_lead: name-only exclusion does not disqualify
# ---------------------------------------------------------------------------

def test_score_lead_not_disqualified_on_name_only_exclude():
    company = {
        "name": "Consulting Capital Real Estate",
        "industry": "real estate",
        "description": "Riyadh off-plan residential developer.",
        "hq_geo": "Saudi Arabia",
    }
    icp = _icp(exclude_keywords=["consulting", "it"], industries=["real estate"],
               geos=["Saudi Arabia"])
    contact = {"title": "CEO"}
    signals = [{"kind": "funding", "strength": 0.9, "signal_date": "2026-05-30"}]
    out = score_lead(company, contact, signals, icp)
    assert out["disqualified"] is False
    assert out["score"] > 0.0


def test_score_lead_disqualified_on_real_description_exclude():
    company = {
        "name": "Acme RE",
        "industry": "real estate",
        "description": "A staffing and recruitment consultancy.",
    }
    icp = _icp(exclude_keywords=["staffing"])
    out = score_lead(company, {"title": "CEO"}, [], icp)
    assert out["disqualified"] is True
    assert out["score"] == 0.0


# ---------------------------------------------------------------------------
# helper-level guard
# ---------------------------------------------------------------------------

def test_contains_any_word_boundary_helper():
    assert icp_mod._contains_any_word("Capital markets", ["it"]) == []
    assert icp_mod._contains_any_word("IT services", ["it"]) == ["it"]
    assert icp_mod._contains_any_word("a consulting firm", ["consulting"]) == ["consulting"]
    assert icp_mod._contains_any_word("", ["anything"]) == []
    assert icp_mod._contains_any_word("text", []) == []


# ---------------------------------------------------------------------------
# seniority_of: all C-level abbreviations rank as c_suite (PF.2)
# ---------------------------------------------------------------------------

def test_seniority_of_recognises_all_c_level_abbreviations():
    for t in ["CFO", "CTO", "CMO", "CHRO", "CRO", "CCO", "CPO", "CDO",
              "Chief Financial Officer", "Chief Human Resources Officer"]:
        assert icp_mod.seniority_of(t) == "c_suite", f"{t} -> {icp_mod.seniority_of(t)}"


def test_seniority_of_keeps_lower_tiers():
    assert icp_mod.seniority_of("VP of Sales") == "vp"
    assert icp_mod.seniority_of("Head of Investments") == "director"
    assert icp_mod.seniority_of("Marketing Manager") == "manager"
    assert icp_mod.seniority_of("Software Engineer") == "other"
    assert icp_mod.seniority_of(None) == "other"
