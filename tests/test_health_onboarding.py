"""First-run onboarding affordances + health visibility (P0.4).

A web-only user must understand the system state and know what to do next without
SSHing in. These tests pin:

  * health.config_status(): no-network readiness (llm/search/telegram) for the chip;
  * health.snapshot(): a cached LIVE search probe behind GET /health;
  * the dashboard shows a health chip and, with no ICP, a first-run hero CTA;
  * empty states link to real actions and never tell the user to run cli.py.
"""

from __future__ import annotations

import pytest

from prospector import db, health, icp as icp_mod
from prospector.web.app import create_app


@pytest.fixture
def empty(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


# ---------------------------------------------------------------------------
# health module
# ---------------------------------------------------------------------------

def test_config_status_shape():
    s = health.config_status()
    for k in ("llm", "search_configured", "telegram"):
        assert k in s and isinstance(s[k], bool)


def test_snapshot_search_ok_when_gnews_returns(monkeypatch):
    from prospector import search
    health.reset()
    monkeypatch.setattr(search, "_gnews", lambda *a, **k: [{"url": "u", "title": "t",
                                                            "description": ""}],
                        raising=False)
    monkeypatch.setattr(search, "_searxng", lambda *a, **k: [], raising=False)
    snap = health.snapshot(use_cache=False)
    assert snap["search_ok"] is True
    assert snap["gnews"] is True
    assert snap["searxng"] is False


def test_snapshot_search_down_when_all_empty(monkeypatch):
    from prospector import search
    health.reset()
    monkeypatch.setattr(search, "_gnews", lambda *a, **k: [], raising=False)
    monkeypatch.setattr(search, "_searxng", lambda *a, **k: [], raising=False)
    snap = health.snapshot(use_cache=False)
    assert snap["search_ok"] is False


def test_health_endpoint_returns_json(empty, monkeypatch):
    from prospector import search
    health.reset()
    monkeypatch.setattr(search, "_gnews", lambda *a, **k: [{"url": "u", "title": "t",
                                                            "description": ""}],
                        raising=False)
    monkeypatch.setattr(search, "_searxng", lambda *a, **k: [], raising=False)
    r = _client().get("/health")
    assert r.status_code == 200
    data = r.get_json()
    assert data["search_ok"] is True


# ---------------------------------------------------------------------------
# dashboard onboarding
# ---------------------------------------------------------------------------

def test_dashboard_has_health_chip(empty):
    # engine health now lives in the persistent sidebar (rendered on every page,
    # progressively filled from /health). Assert the indicator + its probe wiring.
    body = _client().get("/").data.decode()
    assert "navhealth" in body
    assert "health-mini" in body
    assert "search" in body.lower()    # the indicator labels the search backend


def test_dashboard_first_run_hero_when_no_icp(empty):
    body = _client().get("/").data.decode()
    assert "/icps" in body             # a link to create an ICP
    assert "hero" in body.lower()      # a prominent first-run block


def test_leads_empty_state_has_cta_not_cli(empty):
    body = _client().get("/leads").data.decode()
    assert "cli.py" not in body
    assert "/icps" in body or "Run" in body


def test_signals_empty_state_no_cli(empty):
    assert "cli.py" not in _client().get("/signals").data.decode()


def test_lead_contact_empty_state_no_cli(empty):
    cfg = icp_mod.default_icp("X", industries=["saas"])
    icp_id = db.upsert_icp(empty, "X", cfg)
    cid = db.upsert_company(empty, {"name": "Acme", "source": "t"})
    sid = db.insert_signal(empty, {"company_id": cid, "kind": "funding",
                                   "title": "Acme raises", "strength": 0.9})
    lead_id = db.upsert_lead(empty, {"company_id": cid, "icp_id": icp_id, "score": 70,
                                     "top_signal_id": sid, "status": "qualified"})
    assert "cli.py" not in _client().get(f"/lead/{lead_id}").data.decode()
