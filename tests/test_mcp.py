"""MCP server (P3.1): drive Prospector from Claude in natural language.

the standout differentiator. The tool LOGIC lives in plain functions
(tested here against a temp DB, offline); the FastMCP layer is a thin wrapper.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod, mcp_server as M


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    monkeypatch.setattr("prospector.llm.json_complete",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")))
    return db.init_db(dbpath)


def _seed(conn):
    icp_id = db.upsert_icp(conn, "KSA RE", icp_mod.default_icp(
        "KSA RE", industries=["real estate"], geos=["Saudi Arabia"]))
    cid = db.upsert_company(conn, {"name": "Acme", "website": "https://acme.com",
                                   "source": "t"})
    db.upsert_contact(conn, {"company_id": cid, "name": "Sara CEO", "title": "CEO",
                             "email": "sara@acme.com"})
    ct = db.get_contacts(conn, cid)[0]
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Acme raises $10M", "strength": 0.9})
    lead_id = db.upsert_lead(conn, {"company_id": cid, "contact_id": ct["id"],
                                    "icp_id": icp_id, "score": 88, "top_signal_id": sid,
                                    "status": "qualified", "reason": "fresh funding"})
    return icp_id, lead_id


def test_list_icps(conn):
    _seed(conn)
    out = M.tool_list_icps()
    assert any(i["name"] == "KSA RE" for i in out)


def test_find_leads(conn):
    _seed(conn)
    leads = M.tool_find_leads(min_score=50, limit=10)
    assert leads and leads[0]["company"] == "Acme"
    assert leads[0]["score"] == 88
    assert leads[0]["signal"] == "funding"


def test_find_leads_unknown_icp(conn):
    _seed(conn)
    out = M.tool_find_leads(icp_name="nope")
    assert out and "error" in out[0]


def test_lead_detail(conn):
    _seed(conn)
    _, lead_id = _seed(conn) if False else (None, None)
    lead_id = M.tool_find_leads(min_score=50)[0]["id"]
    d = M.tool_lead_detail(lead_id)
    assert d["company"] == "Acme"
    assert d["signals"] and d["signals"][0]["kind"] == "funding"
    assert d["contact"]["email"] == "sara@acme.com"


def test_lead_detail_email_status_is_honest_label(conn):
    """The MCP path must use the honest email label, never the raw 'verified'
    (the address is a guess; only the domain MX was checked). An LLM reading
    'verified' would overstate confidence to the user."""
    from prospector import enrich
    icp_id, _ = _seed(conn)
    cid = db.upsert_company(conn, {"name": "Beta", "website": "https://beta.com",
                                   "source": "t"})
    db.upsert_contact(conn, {"company_id": cid, "name": "Omar CEO", "title": "CEO",
                             "email": "omar@beta.com", "email_status": "verified"})
    ct = db.get_contacts(conn, cid)[0]
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Beta raises", "strength": 0.9})
    lead_id = db.upsert_lead(conn, {"company_id": cid, "contact_id": ct["id"],
                                    "icp_id": icp_id, "score": 80, "top_signal_id": sid,
                                    "status": "qualified", "reason": "x"})
    d = M.tool_lead_detail(lead_id)
    assert d["contact"]["email_status"] == enrich.email_status_label("verified")
    assert d["contact"]["email_status"] != "verified"


def test_query_analytics(conn):
    _seed(conn)
    a = M.tool_query_analytics()
    assert "leads" in a and "signal_mix" in a


def test_draft_outreach_offline(conn):
    _seed(conn)
    lead_id = M.tool_find_leads(min_score=50)[0]["id"]
    out = M.tool_draft_outreach(lead_id, channel="email")
    assert out.get("body")            # fallback body when LLM offline


def test_draft_outreach_refuses_suppressed(conn):
    _seed(conn)
    db.add_suppression(conn, "sara@acme.com")
    lead_id = M.tool_find_leads(min_score=50)[0]["id"]
    out = M.tool_draft_outreach(lead_id)
    assert "error" in out and "contact" in out["error"].lower()


def test_create_icp(conn):
    res = M.tool_create_icp("SaaS", industries=["saas", "software"], titles=["CEO"])
    assert res["name"] == "SaaS"
    assert db.get_icp_by_name(conn, "SaaS")["config"]["industries"] == ["saas", "software"]


def test_suppress(conn):
    _seed(conn)
    lead_id = M.tool_find_leads(min_score=50)[0]["id"]
    res = M.tool_suppress(lead_id)
    assert res.get("suppressed")
    assert db.is_suppressed(conn, "sara@acme.com")


def test_find_people_via_mcp(conn, monkeypatch):
    # People-first from Claude: seed an ICP, fake the search backend, run the tool.
    db.upsert_icp(conn, "KSA marketing", icp_mod.default_icp(
        "KSA marketing", titles=["CMO", "Marketing Director"], geos=["Saudi Arabia"]))

    def fake_search(query, *, limit=10, time_range=None, language=None):
        if "linkedin.com/in" in query:
            return [{
                "url": "https://sa.linkedin.com/in/ahmed",
                "title": "Ahmed Al-Rashid - Chief Marketing Officer - ACME Holding | LinkedIn",
                "description": "CMO at ACME Holding. Riyadh, Saudi Arabia.",
            }]
        return []  # no website -> stays offline (no DNS), email 'unknown'

    monkeypatch.setattr("prospector.search.search", fake_search)
    out = M.tool_find_people("KSA marketing", limit=10)
    assert out.get("found", 0) >= 1
    assert out.get("leads_created", 0) >= 1
    contacts = conn.execute("SELECT name FROM contacts").fetchall()
    assert any(c["name"] == "Ahmed Al-Rashid" for c in contacts)


def test_find_people_unknown_icp(conn):
    out = M.tool_find_people("does-not-exist")
    assert "error" in out


def test_build_server_registers_tools():
    srv = M.build_server()
    assert srv is not None


def test_mcp_create_icp_exposes_all_icp_fields():
    """The MCP create_icp tool must accept the full ICP field set (parity with the
    CLI/web), not just 5 of 9 -- so disqualifiers/languages/sizes/seeds are
    configurable over the headline MCP surface."""
    import asyncio
    srv = M.build_server()
    tools = asyncio.run(srv.list_tools())
    create = next(t for t in tools if t.name == "create_icp")
    props = set(create.inputSchema["properties"].keys())
    for field in ("name", "titles", "industries", "geos", "keywords",
                  "exclude_keywords", "competitors", "sizes", "languages",
                  "seed_companies"):
        assert field in props, f"create_icp missing {field}"


def test_mcp_create_icp_persists_exclude_and_languages(conn):
    """End-to-end: an exclude_keyword/language set over MCP actually lands in the
    stored ICP config."""
    M.tool_create_icp("Lang ICP", titles="CEO", exclude_keywords="student,intern",
                      languages="fr")
    rec = db.get_icp_by_name(conn, "Lang ICP")
    assert "student" in rec["config"]["exclude_keywords"]
    assert rec["config"]["languages"] == ["fr"]
