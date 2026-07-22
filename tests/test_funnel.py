"""Pipeline funnel metrics for the dashboard (P5.8).

A monotonic funnel: each stage counts leads that reached AT LEAST that lifecycle
stage (new < qualified < contacted < replied < booked), so a booked lead also
counts toward contacted/replied. Disqualified leads are excluded but reported.
"""

from __future__ import annotations

import pytest

from prospector import db


@pytest.fixture
def memdb():
    return db.init_db(":memory:")


def _lead(conn, status, score=50):
    cid = db.upsert_company(conn, {"name": f"C{status}{score}-{id(object())%9999}"})
    lid = db.upsert_lead(conn, {"company_id": cid, "score": score})
    db.update_lead_status(conn, lid, status)
    return lid


def test_funnel_is_monotonic_cumulative(memdb):
    _lead(memdb, "new")
    _lead(memdb, "qualified")
    _lead(memdb, "contacted")
    _lead(memdb, "replied")
    _lead(memdb, "booked")
    _lead(memdb, "disqualified")

    f = db.lead_funnel(memdb)
    by = {s["name"]: s["count"] for s in f["stages"]}
    # 5 non-disqualified leads reached "leads"; each later stage drops by one
    assert by["leads"] == 5
    assert by["qualified"] == 4      # qualified, contacted, replied, booked
    assert by["contacted"] == 3
    assert by["replied"] == 2
    assert by["booked"] == 1
    assert f["disqualified"] == 1
    # stage counts never increase down the funnel
    counts = [s["count"] for s in f["stages"]]
    assert counts == sorted(counts, reverse=True)


def test_funnel_empty(memdb):
    f = db.lead_funnel(memdb)
    assert all(s["count"] == 0 for s in f["stages"])
    assert f["disqualified"] == 0


def test_funnel_filtered_by_icp(memdb):
    icp_a = db.upsert_icp(memdb, "A", {"titles": []})
    icp_b = db.upsert_icp(memdb, "B", {"titles": []})
    ca = db.upsert_company(memdb, {"name": "Aco"})
    db.update_lead_status(memdb, db.upsert_lead(memdb, {"company_id": ca, "icp_id": icp_a,
                                                        "score": 70}), "contacted")
    cb = db.upsert_company(memdb, {"name": "Bco"})
    db.upsert_lead(memdb, {"company_id": cb, "icp_id": icp_b, "score": 70})  # status new

    fa = db.lead_funnel(memdb, icp_id=icp_a)
    by = {s["name"]: s["count"] for s in fa["stages"]}
    assert by["contacted"] == 1 and by["leads"] == 1


# ---------------------------------------------------------------------------
# F8: the 'Hottest leads' widget must not be permanently empty (the hardcoded
# min_score=70 exceeded the engine's realistic ceiling, so it contradicted the
# KPI strip showing dozens of leads).
# ---------------------------------------------------------------------------
def test_weekly_report_ranks_top_leads_below_70(memdb):
    from prospector import campaign
    for sc in (64.9, 62.0, 55.0):
        cid = db.upsert_company(memdb, {"name": f"Co{sc}"})
        db.upsert_lead(memdb, {"company_id": cid, "score": sc})
    rep = campaign.weekly_report(memdb)
    # All leads score < 70; they must still be ranked, not dropped to an empty
    # 'No leads yet' widget.
    assert len(rep["top_leads"]) == 3
    assert rep["top_leads"][0]["score"] == 64.9   # highest first


# ---------------------------------------------------------------------------
# Lead lookup scaling: opening a lead must be a point lookup, not a linear scan
# of a capped list_leads() (which 404s any lead past the cap).
# ---------------------------------------------------------------------------
def test_get_lead_full_returns_joined_display_row(memdb):
    cid = db.upsert_company(memdb, {"name": "Acme", "website": "https://acme.com",
                                    "industry": "RE"})
    ctid = db.upsert_contact(memdb, {"company_id": cid, "name": "Dana", "title": "CEO",
                                     "email": "dana@acme.com"})
    sid = db.insert_signal(memdb, {"company_id": cid, "kind": "funding",
                                   "title": "Acme raises", "strength": 0.9})
    lid = db.upsert_lead(memdb, {"company_id": cid, "contact_id": ctid,
                                 "score": 70, "top_signal_id": sid, "reason": "fit"})
    row = db.get_lead_full(memdb, lid)
    assert row["id"] == lid
    assert row["company_name"] == "Acme"
    assert row["contact_name"] == "Dana"
    assert row["signal_kind"] == "funding"
    assert db.get_lead_full(memdb, 999999) is None
