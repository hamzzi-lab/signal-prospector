"""Social-signal company resolution (P3.3): unlock competitor_engagement.

Social detectors surface post_engagement / competitor_engagement signals but
usually cannot attribute them to a company, so they persist with company_id NULL
and never become leads. This pass resolves the ORGANIZATION that authored/acted in
the post (a potential buyer) and links the signal to it, so the next rescore
materializes a lead.

Never fabricates: a competitor mentioned in the post is NOT the prospect (the
actor is); geo/generic terms are rejected; an unresolved or unclear post is left
unlinked. Mark-only-on-verdict: a signal the resolver did not return a verdict for
(LLM error) stays pending for retry, never silently abandoned.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod, pipeline
from prospector.signals import social_resolve as sr


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


@pytest.fixture
def icp():
    return {"name": "KSA RE", "industries": ["real estate"],
            "geos": ["Saudi Arabia", "Riyadh"], "keywords": ["off-plan"],
            "competitors": ["ROSHN"]}


def _seed_social(conn, *, kind="competitor_engagement",
                 url="https://x.com/devco/status/1", summary="DevCo commented on ROSHN's launch",
                 strength=0.75):
    return db.insert_signal(conn, {
        "company_id": None, "kind": kind, "title": summary, "summary": summary,
        "url": url, "source": "social:x", "strength": strength,
    })


# --- selection --------------------------------------------------------------

def test_list_unresolved_social_signals_selects_companyless_social(conn):
    s1 = _seed_social(conn, kind="competitor_engagement", url="u1")
    s2 = _seed_social(conn, kind="post_engagement", url="u2", strength=0.55)
    # a social signal already linked to a company is NOT a candidate
    cid = db.upsert_company(conn, {"name": "Linked Co", "source": "t"})
    db.insert_signal(conn, {"company_id": cid, "kind": "post_engagement",
                            "title": "x", "summary": "x", "url": "u3", "strength": 0.55})
    # a non-social signal is never a candidate
    db.insert_signal(conn, {"company_id": None, "kind": "funding", "title": "y",
                            "summary": "y", "url": "u4", "strength": 0.95})
    rows = db.list_unresolved_social_signals(conn, limit=10)
    ids = {r["id"] for r in rows}
    assert ids == {s1, s2}
    # ordered by strength desc: competitor_engagement (0.75) before post (0.55)
    assert rows[0]["id"] == s1


def test_list_unresolved_excludes_already_attempted(conn):
    s1 = _seed_social(conn, url="u1")
    db.update_signal(conn, s1, company_resolved_at="2026-06-02T00:00:00")
    assert db.list_unresolved_social_signals(conn, limit=10) == []


# --- resolution behavior ----------------------------------------------------

def test_resolves_actor_company_and_links_signal(conn, icp):
    sid = _seed_social(conn, summary="DevCo's head of sales commented on ROSHN's launch")
    stats = sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: "DevCo"}, limit=10)
    assert stats["resolved"] == 1
    row = dict(conn.execute("SELECT company_id, company_resolved_at FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_id"] is not None
    assert row["company_resolved_at"] is not None
    assert db.get_company(conn, row["company_id"])["name"] == "DevCo"


def test_does_not_resolve_the_competitor_as_prospect(conn, icp):
    """The competitor mentioned in the post must never become the prospect."""
    sid = _seed_social(conn, summary="Big news from ROSHN about its launch")
    stats = sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: "ROSHN"}, limit=10)
    row = dict(conn.execute("SELECT company_id, company_resolved_at FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_id"] is None                # ROSHN is the competitor, not a lead
    assert row["company_resolved_at"] is not None   # attempted, not retried
    assert stats["resolved"] == 0


def test_rejects_geo_generic_resolution(conn, icp):
    sid = _seed_social(conn, summary="Saudi Arabia real estate is booming")
    sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: "Saudi Arabia"}, limit=10)
    row = dict(conn.execute("SELECT company_id FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_id"] is None


@pytest.mark.parametrize("variant", [
    "ROSHN Group", "Roshn Real Estate", "ROSHN Properties", "ROSHN (PIF)", "roshn holding",
])
def test_competitor_alias_or_suffix_does_not_leak(conn, icp, variant):
    """A competitor returned in ANY surface form (alias/suffix/longer) must never
    be linked as a prospect -- the exact-match guard was insufficient."""
    sid = _seed_social(conn, summary=f"Big launch news from {variant}")
    stats = sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: variant}, limit=10)
    row = dict(conn.execute("SELECT company_id, company_resolved_at FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_id"] is None                # competitor variant blocked
    assert row["company_resolved_at"] is not None   # attempted, not retried
    assert stats["resolved"] == 0


@pytest.mark.parametrize("platform", ["LinkedIn", "X", "Twitter", "Reddit", "YouTube"])
def test_platform_names_rejected(conn, icp, platform):
    sid = _seed_social(conn)
    sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: platform}, limit=10)
    row = dict(conn.execute("SELECT company_id FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_id"] is None


def test_reuses_existing_company_by_name_no_duplicate(conn, icp):
    """A resolved actor that already exists (e.g. a domained funding-sourced
    company) is reused, not duplicated -- so its signals stay on one lead."""
    existing = db.upsert_company(conn, {"name": "DevCo", "domain": "devco.com",
                                        "source": "funding"})
    sid = _seed_social(conn, summary="DevCo engaged with ROSHN's launch")
    sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: "DevCo"}, limit=10)
    row = dict(conn.execute("SELECT company_id FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_id"] == existing            # merged onto the existing row
    n = conn.execute("SELECT COUNT(*) FROM companies WHERE name_normalized=?",
                     (db.normalize_name("DevCo"),)).fetchone()[0]
    assert n == 1                                   # no duplicate domainless row


def test_unresolved_post_is_marked_attempted_not_linked(conn, icp):
    sid = _seed_social(conn, summary="Some anonymous person's hot take")
    sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {sid: None}, limit=10)
    row = dict(conn.execute("SELECT company_id, company_resolved_at FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_id"] is None
    assert row["company_resolved_at"] is not None   # LLM gave a verdict (no company)


def test_missing_verdict_leaves_signal_pending(conn, icp):
    """A signal the resolver did not return a verdict for (LLM error) is NOT marked
    -> stays pending for a retry next run."""
    sid = _seed_social(conn)
    stats = sr.resolve_social_companies(
        conn, icp, resolve_fn=lambda rows, icp: {}, limit=10)   # resolver returned nothing
    row = dict(conn.execute("SELECT company_id, company_resolved_at FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_resolved_at"] is None       # pending
    assert stats["pending"] == 1 and stats["resolved"] == 0


def test_resolution_is_idempotent(conn, icp):
    sid = _seed_social(conn)
    rf = lambda rows, icp: {sid: "DevCo"}
    first = sr.resolve_social_companies(conn, icp, resolve_fn=rf, limit=10)
    second = sr.resolve_social_companies(conn, icp, resolve_fn=rf, limit=10)
    assert first["resolved"] == 1
    assert second["attempted"] == 0   # nothing left to resolve


def test_llm_unavailable_bails_without_marking(monkeypatch, conn, icp):
    sid = _seed_social(conn)
    monkeypatch.setattr(sr.config, "have_llm", lambda: False)
    stats = sr.resolve_social_companies(conn, icp, limit=10)   # real path, LLM down
    assert stats["attempted"] == 0
    row = dict(conn.execute("SELECT company_resolved_at FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["company_resolved_at"] is None         # left pending for when LLM returns


def test_resolved_social_signal_becomes_a_lead(conn, icp):
    """End-to-end unlock: a resolved competitor_engagement signal materializes a
    scoreable lead on rescore (it had none before, company_id was NULL)."""
    icp_id = db.upsert_icp(conn, icp["name"], icp)
    sid = _seed_social(conn, summary="DevCo VP engaged with ROSHN's campaign")
    assert db.list_leads(conn, icp_id=icp_id) == []   # no lead before resolution
    sr.resolve_social_companies(conn, icp, resolve_fn=lambda rows, icp: {sid: "DevCo"}, limit=10)
    pipeline.rescore(conn, icp, icp_id)
    leads = db.list_leads(conn, icp_id=icp_id)
    assert len(leads) == 1
    assert leads[0]["company_name"] == "DevCo"
    assert leads[0]["signal_kind"] == "competitor_engagement"


def test_pipeline_runs_social_resolution_before_score(monkeypatch, conn, icp):
    icp_id = db.upsert_icp(conn, icp["name"], icp)
    sid = _seed_social(conn, summary="DevCo VP engaged with ROSHN's campaign")
    monkeypatch.setattr(sr.config, "have_llm", lambda: True)
    monkeypatch.setattr(sr, "_llm_resolve", lambda rows, icp: {sid: "DevCo"})
    stats = pipeline.run(
        conn, icp, icp_id=icp_id, search_fn=lambda *a, **k: [],
        fetch_fn=lambda u, **k: "", detect=False, deepen=False,
        do_enrich=False, draft=False, resolve_social=True,
    )
    assert stats["resolve_social"]["resolved"] == 1
    leads = db.list_leads(conn, icp_id=icp_id)
    assert any(l["company_name"] == "DevCo" for l in leads)


def test_resolve_respects_limit(conn, icp):
    for i in range(3):
        _seed_social(conn, url=f"u{i}")
    seen = {}

    def rf(rows, icp):
        seen["n"] = len(rows)
        return {r["id"]: None for r in rows}

    sr.resolve_social_companies(conn, icp, resolve_fn=rf, limit=2)
    assert seen["n"] == 2   # selection capped at limit before the resolver is called
