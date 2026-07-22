"""Browser-triggered engine runs (P0.1, web layer).

A web-only user must be able to run the engine and watch it finish without ever
opening a terminal. These tests pin the route contract:

  * POST /icp/<id>/run starts a background job (kind run/detect/enrich) and
    redirects; the form params (limit) reach start_job;
  * a bad/unknown kind starts nothing;
  * GET /jobs/<id> returns the job state as JSON for polling (404 if missing);
  * the dashboard renders a 'Run now' control for an ICP and a last-run banner.

start_job is monkeypatched so these stay offline and thread-free (the real
background path is covered in test_jobs.py).
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod
from prospector.web.app import create_app


@pytest.fixture
def seeded(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", titles=["CEO"], industries=["real estate"],
                              geos=["Saudi Arabia"])
    icp_id = db.upsert_icp(conn, cfg["name"], cfg)
    return conn, icp_id


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_run_route_starts_job_and_redirects(seeded, monkeypatch):
    conn, icp_id = seeded
    calls = {}

    def fake_start(kind, *, icp_id=None, params=None, **kw):
        calls.update(kind=kind, icp_id=icp_id, params=params)
        return 42

    monkeypatch.setattr("prospector.jobs.start_job", fake_start)
    r = _client().post(f"/icp/{icp_id}/run", data={"kind": "detect", "limit": "5"})
    assert r.status_code in (301, 302)
    assert calls["kind"] == "detect"
    assert calls["icp_id"] == icp_id
    assert calls["params"]["limit"] == 5


def test_run_route_accepts_find_people(seeded, monkeypatch):
    # The browser "Find people" button posts kind=find_people; the route must
    # accept it and start the people-first background job.
    conn, icp_id = seeded
    calls = {}
    monkeypatch.setattr("prospector.jobs.start_job",
                        lambda kind, **kw: calls.setdefault("kind", kind) or 7)
    r = _client().post(f"/icp/{icp_id}/run", data={"kind": "find_people", "limit": "5"})
    assert r.status_code in (301, 302)
    assert calls["kind"] == "find_people"


def test_run_route_defaults_to_full_run(seeded, monkeypatch):
    conn, icp_id = seeded
    calls = {}
    monkeypatch.setattr("prospector.jobs.start_job",
                        lambda kind, **kw: calls.setdefault("kind", kind) or 1)
    _client().post(f"/icp/{icp_id}/run", data={})
    assert calls["kind"] == "run"


def test_run_route_rejects_unknown_kind(seeded, monkeypatch):
    conn, icp_id = seeded
    started = []
    monkeypatch.setattr("prospector.jobs.start_job",
                        lambda kind, **kw: started.append(kind) or 1)
    r = _client().post(f"/icp/{icp_id}/run", data={"kind": "DROP TABLE"})
    assert r.status_code in (301, 302, 400)
    assert started == []          # nothing was launched


def test_run_route_unknown_icp_starts_nothing(seeded, monkeypatch):
    started = []
    monkeypatch.setattr("prospector.jobs.start_job",
                        lambda kind, **kw: started.append(kind) or 1)
    r = _client().post("/icp/999999/run", data={"kind": "run"})
    assert r.status_code in (301, 302, 404)
    assert started == []


def test_jobs_status_json(seeded):
    conn, icp_id = seeded
    jid = db.create_job(conn, "detect", icp_id=icp_id)
    db.update_job(conn, jid, status="done", stats={"total_found": 3})
    r = _client().get(f"/jobs/{jid}")
    assert r.status_code == 200
    data = r.get_json()
    assert data["status"] == "done"
    assert data["stats"]["total_found"] == 3
    assert data["kind"] == "detect"


def test_jobs_status_404_for_missing(seeded):
    r = _client().get("/jobs/999999")
    assert r.status_code == 404


def test_dashboard_shows_run_control_and_last_run(seeded):
    conn, icp_id = seeded
    # a finished job should surface as a last-run banner
    jid = db.create_job(conn, "run", icp_id=icp_id)
    db.update_job(conn, jid, status="done",
                  stats={"detect": {"total_found": 2}})
    body = _client().get("/").data.decode()
    # a 'Run now' affordance exists for the ICP (form posting to the run route)
    assert f"/icp/{icp_id}/run" in body
    # the last run is surfaced (status word appears)
    assert "done" in body.lower()
