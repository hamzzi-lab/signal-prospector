"""Fuzzy company-name matching (P3.5): merge near-duplicate companies.

P3.3 resolves company names from noisy social text, so the same org can arrive as
"Qetaifan" and "Qetaifan Projects" -- exact name_normalized dedup misses these and
splits a company's signals across two weak leads. find_company_fuzzy reuses an
existing company when one name's tokens are a (fuzzy) SUBSET of the other's.

Safety is the point: the subset-containment gate prevents merging two genuinely
different orgs that merely share a distinctive token ("Qetaifan Projects" vs
"Qetaifan Island"). A higher score alone would NOT prevent that; the structural
gate does. Generic/short single tokens never trigger a merge.
"""

from __future__ import annotations

import pytest

from prospector import db
from prospector.signals import social_resolve as sr


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def _co(conn, name, **extra):
    return db.upsert_company(conn, {"name": name, "source": "t", **extra})


# --- must MERGE (one name's tokens are a subset of the other's) --------------

@pytest.mark.parametrize("existing,query", [
    ("Qetaifan Projects", "Qetaifan"),
    ("Qetaifan", "Qetaifan Projects"),
    ("Dar Al Arkan Real Estate", "Dar Al Arkan"),
    ("DAMAC Properties", "DAMAC"),
    ("Qetaifan Project", "Qetaifan Projects"),   # token-level variant (Project/Projects)
])
def test_fuzzy_finds_subset_match(conn, existing, query):
    cid = _co(conn, existing)
    match = db.find_company_fuzzy(conn, query)
    assert match is not None and match["id"] == cid


# --- must NOT merge (different entities / generic / short) -------------------

@pytest.mark.parametrize("existing,query", [
    ("Qetaifan Island", "Qetaifan Projects"),   # shared distinctive token, different entity
    ("Vision Real Estate", "Vision Invest"),     # shared generic-ish token, different entity
    ("DataCorp", "DevCo"),                        # unrelated
    ("Emaar Properties", "Aldar Properties"),     # only the generic 'Properties' in common
])
def test_fuzzy_rejects_non_subset(conn, existing, query):
    _co(conn, existing)
    assert db.find_company_fuzzy(conn, query) is None


@pytest.mark.parametrize("existing,query", [
    ("Sumou Holding", "Sumo Holding"),      # short-token 1-char diff = different word
    ("Retal Urban Development", "Retail Urban Development"),  # retal != retail (short)
])
def test_fuzzy_rejects_short_token_near_miss(conn, existing, query):
    """A 1-char difference in a SHORT token is a different word, not a typo --
    fuzzy token-equality must not merge these distinct orgs."""
    _co(conn, existing)
    assert db.find_company_fuzzy(conn, query) is None


@pytest.mark.parametrize("existing,query", [
    ("Knowledge Economic City", "Economic City"),   # subset of purely generic tokens
    ("ACME Real Estate Co", "Real Estate Co"),       # all-generic subset
    ("King Abdullah Economic City", "Economic City"),
])
def test_fuzzy_rejects_generic_only_subset(conn, existing, query):
    """A subset made only of generic/industry tokens must not merge -- it would
    vacuum unrelated companies that all carry 'Real Estate' / 'Economic City'."""
    _co(conn, existing)
    assert db.find_company_fuzzy(conn, query) is None


def test_fuzzy_match_is_deterministic(conn):
    """With several fuzzy candidates, the lowest-id (stable) one is returned."""
    first = _co(conn, "Qetaifan Projects")
    _co(conn, "Qetaifan Development Company")
    assert db.find_company_fuzzy(conn, "Qetaifan")["id"] == first


def test_fuzzy_rejects_short_generic_token(conn):
    # a short (<4 char) lone token must not vacuum up longer names containing it
    _co(conn, "Co Investments Group")
    assert db.find_company_fuzzy(conn, "Co") is None
    _co(conn, "PIF Holdings")
    assert db.find_company_fuzzy(conn, "PIF") is None   # 3-char lone token -> too short


def test_fuzzy_returns_none_when_no_company(conn):
    assert db.find_company_fuzzy(conn, "Anything") is None


def test_fuzzy_exact_normalized_still_matches(conn):
    cid = _co(conn, "Dar Al-Arkan")   # punctuation handled by normalize already
    assert db.find_company_fuzzy(conn, "Dar Al Arkan")["id"] == cid


# --- social_resolve uses fuzzy reuse -----------------------------------------

def _seed_social(conn, *, summary, url="https://x.com/a/1"):
    return db.insert_signal(conn, {
        "company_id": None, "kind": "competitor_engagement", "title": summary,
        "summary": summary, "url": url, "source": "social:x", "strength": 0.75})


def test_resolution_reuses_fuzzy_matched_company(conn):
    icp = {"name": "KSA RE", "industries": ["real estate"], "geos": ["Saudi Arabia"],
           "competitors": ["ROSHN"]}
    existing = _co(conn, "Qetaifan Projects", domain="qetaifan.com")
    sid = _seed_social(conn, summary="Qetaifan engaged with a competitor post")
    sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: "Qetaifan"}, limit=10)
    row = dict(conn.execute("SELECT company_id FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_id"] == existing            # merged onto existing, no split
    n = conn.execute("SELECT COUNT(*) FROM companies").fetchone()[0]
    assert n == 1                                   # no near-duplicate created


def test_resolution_does_not_fuzzy_merge_distinct_company(conn):
    icp = {"name": "KSA RE", "industries": ["real estate"], "geos": ["Saudi Arabia"],
           "competitors": ["ROSHN"]}
    _co(conn, "Qetaifan Island")                    # a different entity
    sid = _seed_social(conn, summary="Qetaifan Projects engaged with a competitor post")
    sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: "Qetaifan Projects"}, limit=10)
    names = {r["name"] for r in conn.execute("SELECT name FROM companies")}
    assert names == {"Qetaifan Island", "Qetaifan Projects"}   # both kept, not merged
