"""Firmographic enrichment (P2.3): fill company industry/size/hq_geo so the
scorer's buyer-fit axes actually fire. Free-first (homepage scrape + heuristic,
LLM only to fill gaps), never fabricates.
"""

from __future__ import annotations

import pytest

from prospector import config, db, enrich, icp as icp_mod


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


ICP = {"industries": ["real estate"], "geos": ["Saudi Arabia"], "sizes": []}


def test_heuristic_size_geo_industry(monkeypatch):
    monkeypatch.setattr(config, "have_llm", lambda: False)
    text = ("ACME Development is a real estate company with 51-200 employees, "
            "headquartered in Riyadh, Saudi Arabia.")
    out = enrich.enrich_firmographics({"name": "Acme"}, ICP, text=text)
    assert out.get("size_estimate") == "51-200"
    assert out.get("hq_geo") == "Saudi Arabia"
    assert out.get("industry") == "real estate"


def test_never_fabricate_on_empty_text(monkeypatch):
    monkeypatch.setattr(config, "have_llm", lambda: False)
    assert enrich.enrich_firmographics({"name": "Acme"}, ICP, text="") == {}


def test_llm_fills_gaps(monkeypatch):
    monkeypatch.setattr(config, "have_llm", lambda: True)
    monkeypatch.setattr("prospector.llm.json_complete", lambda *a, **k: {
        "industry": "proptech", "size_estimate": "201-500",
        "hq_geo": "United Arab Emirates", "description": "A proptech firm."})
    out = enrich.enrich_firmographics({"name": "X"}, ICP, text="some homepage text")
    assert out["industry"] in ("real estate", "proptech")  # heuristic or llm
    assert out["size_estimate"] == "201-500"
    assert out["hq_geo"] in ("Saudi Arabia", "United Arab Emirates")


def test_update_company_firmographics_fills_blanks_only(conn):
    cid = db.upsert_company(conn, {"name": "Acme", "source": "t"})
    db.update_company_firmographics(conn, cid, industry="real estate",
                                    size_estimate="51-200", hq_geo="Saudi Arabia")
    c = db.get_company(conn, cid)
    assert c["industry"] == "real estate"
    assert c["size_estimate"] == "51-200"
    # second call must NOT overwrite an already-known value
    db.update_company_firmographics(conn, cid, industry="changed")
    assert db.get_company(conn, cid)["industry"] == "real estate"


def test_run_enrichment_fills_firmographics(conn, monkeypatch):
    monkeypatch.setattr(config, "have_llm", lambda: False)
    icp_id = db.upsert_icp(conn, "RE", icp_mod.default_icp(
        "RE", industries=["real estate"], geos=["Saudi Arabia"]))
    cid = db.upsert_company(conn, {"name": "Acme Dev", "website": "https://acme.example",
                                   "source": "t"})
    db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                            "title": "Acme raises", "strength": 0.9})

    text = "Acme Dev, a real estate developer with 51-200 employees in Saudi Arabia."

    def fetch_fn(url, **k):
        return text

    enrich.run_enrichment(conn, {"industries": ["real estate"],
                                 "geos": ["Saudi Arabia"]},
                          search_fn=lambda *a, **k: [], fetch_fn=fetch_fn, limit=5)
    c = db.get_company(conn, cid)
    assert c["size_estimate"] == "51-200"
    assert c["industry"] == "real estate"
