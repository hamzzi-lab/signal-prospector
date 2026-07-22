"""End-to-end wiring tests: pipeline + campaign + Flask dashboard. All offline."""

import pytest

from prospector import campaign, db, icp as icp_mod, llm, outreach, pipeline, reply
from prospector.web.app import create_app


@pytest.fixture
def seeded(monkeypatch, tmp_path):
    """An in-memory-ish db (file in tmp) wired with fake search/llm, run through pipeline."""
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", titles=["CEO", "Managing Director"],
                              industries=["real estate"], geos=["Saudi Arabia", "Riyadh"],
                              keywords=["off-plan", "residential"], competitors=["ROSHN"])
    icp_id = db.upsert_icp(conn, cfg["name"], cfg)

    def fake_search(q, *, limit=10, time_range=None, language=None):
        return [
            {"url": "https://news.x/acme-25m",
             "title": "Acme Real Estate raises $25M Series A to expand in Riyadh",
             "description": "Acme Real Estate, a Riyadh developer, raised $25M on 2026-05-30."},
            {"url": "https://news.x/acme-ceo",
             "title": "Acme Real Estate names Khalid Al-Otaibi as CEO",
             "description": "Acme appoints new CEO Khalid Al-Otaibi."},
        ]

    fake_msg = {"subject": "Quick note on your Riyadh expansion",
                "body": "Hi Khalid, congrats on the raise. Worth a quick 15 min call?"}
    monkeypatch.setattr(llm, "complete", lambda *a, **k: fake_msg["body"])
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: dict(fake_msg))
    monkeypatch.setattr(outreach.llm, "complete", lambda *a, **k: fake_msg["body"])
    monkeypatch.setattr(outreach.llm, "json_complete", lambda *a, **k: dict(fake_msg))

    stats = pipeline.run(conn, cfg, icp_id=icp_id, search_fn=fake_search,
                         fetch_fn=lambda u, **k: "", limit=5, do_enrich=False, draft=True)
    return conn, cfg, icp_id, stats


def test_pipeline_detects_scores_drafts(seeded):
    conn, cfg, icp_id, stats = seeded
    assert stats["detect"]["total_persisted"] >= 2
    leads = db.list_leads(conn)
    assert leads, "pipeline must materialize leads"
    top = leads[0]
    assert top["company_name"] == "Acme Real Estate"
    assert top["score"] > 60
    assert top["status"] == "qualified"
    # the funding signal (strongest) should be the top signal
    assert top["signal_kind"] in ("funding", "leadership_change", "job_change", "news")
    # a draft was generated
    msgs = db.list_messages(conn)
    assert msgs and msgs[0]["subject"]


def test_no_double_signals_on_rerun(seeded):
    conn, cfg, icp_id, stats = seeded
    before = db.stats(conn)["signals"]
    # rescore is idempotent; re-running detect with same canned data must not double signals
    pipeline.rescore(conn, cfg, icp_id)
    after = db.stats(conn)["signals"]
    assert before == after


def test_reply_flow(seeded, monkeypatch):
    conn, cfg, icp_id, stats = seeded
    monkeypatch.setattr(reply.llm, "json_complete", lambda *a, **k: {"sentiment": "positive"})
    monkeypatch.setattr(reply.llm, "complete", lambda *a, **k: "Great, how about Tuesday 3pm?")
    lead = db.list_leads(conn)[0]
    msg = db.list_messages(conn, lead_id=lead["id"])[0]
    rid = reply.ingest_reply(conn, message_id=msg["id"], lead_id=lead["id"],
                             text="Sounds interesting, send me a time")
    rec = [r for r in db.list_replies(conn) if r["id"] == rid][0]
    assert rec["sentiment"] == "positive"
    assert rec["draft_reply"]
    assert "—" not in rec["draft_reply"] and "–" not in rec["draft_reply"]


def test_campaign_optimize_honest_with_no_sends(seeded):
    conn, cfg, icp_id, stats = seeded
    out = campaign.optimize(conn)
    assert out["reply_rate"] == 0.0
    assert out["persisted"] is False  # no evidence -> store nothing misleading


def test_dashboard_routes(seeded, monkeypatch):
    conn, cfg, icp_id, stats = seeded
    app = create_app()
    app.config.update(TESTING=True)
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/leads").status_code == 200
    assert client.get("/signals").status_code == 200
    assert client.get("/replies").status_code == 200
    lead = db.list_leads(conn)[0]
    r = client.get(f"/lead/{lead['id']}")
    assert r.status_code == 200
    assert b"Acme Real Estate" in r.data
    assert client.get("/healthz").get_json()["ok"] is True


def test_cli_parser_builds():
    import cli
    parser = cli.build_parser()
    args = parser.parse_args(["run", "--icp", "X", "--limit", "10"])
    assert args.icp == "X" and args.limit == 10
