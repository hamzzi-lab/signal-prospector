"""Regression tests for the confirmed Phase 0 adversarial-review findings.

Each test pins the fix for a verified issue:
  F1  reaper: stale running/queued jobs are reset to 'error' on serve startup
  F2  anti-stampede: active_job matches queued+running; create_job has a partial
      unique backstop; start_job dedups a queued job
  F3  ICP create on a duplicate name does not silently overwrite
  F4  ICP rename to an existing name does not 500
  F5  XLSX export honors the status filter (parity with CSV)
  F6  engine-run limit is clamped server-side
  F7  delete_icp is blocked when a campaign (not only a lead) references the ICP
  F8  init_db sets a busy_timeout so concurrent writers retry, not 500
  F9  cross-origin POSTs are rejected (lightweight CSRF defense)
"""

from __future__ import annotations

import sqlite3

import pytest

from prospector import db, icp as icp_mod
from prospector.web.app import create_app


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def _client(testing=True):
    app = create_app()
    if testing:
        app.config.update(TESTING=True)
    return app.test_client()


def _icp(conn, name="KSA RE", **over):
    over.setdefault("industries", ["real estate"])
    return db.upsert_icp(conn, name, icp_mod.default_icp(name, **over))


# --- F1 reaper -------------------------------------------------------------

def test_reap_stale_jobs_resets_running_and_queued(conn):
    icp_id = _icp(conn)
    r = db.create_job(conn, "run", icp_id=icp_id)
    db.update_job(conn, r, status="running")
    q = db.create_job(conn, "detect", icp_id=icp_id)        # stays queued
    d = db.create_job(conn, "enrich", icp_id=icp_id)
    db.update_job(conn, d, status="done")
    n = db.reap_stale_jobs(conn)
    assert n == 2
    assert db.get_job(conn, r)["status"] == "error"
    assert db.get_job(conn, q)["status"] == "error"
    assert db.get_job(conn, r)["error"]
    assert db.get_job(conn, r)["finished_at"]
    assert db.get_job(conn, d)["status"] == "done"          # untouched


def test_create_app_reap_resets_running(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    c = db.init_db(dbpath)
    icp_id = _icp(c)
    j = db.create_job(c, "run", icp_id=icp_id)
    db.update_job(c, j, status="running")
    create_app(reap=True)                                   # serve-startup reap
    assert db.get_job(c, j)["status"] == "error"


# --- F2 anti-stampede ------------------------------------------------------

def test_active_job_matches_queued_and_running(conn):
    icp_id = _icp(conn)
    j = db.create_job(conn, "detect", icp_id=icp_id)         # queued
    assert db.active_job(conn, "detect", icp_id)["id"] == j
    db.update_job(conn, j, status="running")
    assert db.active_job(conn, "detect", icp_id)["id"] == j
    db.update_job(conn, j, status="done")
    assert db.active_job(conn, "detect", icp_id) is None


def test_create_job_duplicate_active_is_blocked(conn):
    icp_id = _icp(conn)
    db.create_job(conn, "detect", icp_id=icp_id)            # queued (active)
    with pytest.raises(sqlite3.IntegrityError):
        db.create_job(conn, "detect", icp_id=icp_id)        # 2nd active dup


def test_start_job_dedups_queued(conn, monkeypatch, tmp_path):
    from prospector import jobs
    icp_id = _icp(conn)
    existing = db.create_job(conn, "detect", icp_id=icp_id)  # queued
    before = len(db.list_jobs(conn))
    jid = jobs.start_job("detect", icp_id=icp_id,
                         search_fn=lambda *a, **k: [], db_path=db.config.DB_PATH)
    assert jid == existing
    assert len(db.list_jobs(conn)) == before


# --- F3/F4 ICP name collisions --------------------------------------------

def test_icp_create_duplicate_name_does_not_overwrite(conn):
    _icp(conn, name="Acme ICP", industries=["original"])
    body = _client().post("/icps", data={"name": "Acme ICP", "industries": "changed"},
                          follow_redirects=True).data.decode().lower()
    assert "flash-error" in body or "exists" in body
    rec = db.get_icp_by_name(conn, "Acme ICP")
    assert rec["config"]["industries"] == ["original"]      # not overwritten


def test_icp_rename_to_existing_name_no_500(conn):
    _icp(conn, name="Alpha")
    b = _icp(conn, name="Beta")
    r = _client().post(f"/icp/{b}/edit",
                       data={"name": "Alpha", "industries": "x"},
                       follow_redirects=True)
    assert r.status_code == 200                              # no crash
    assert "flash-error" in r.data.decode().lower() or "exists" in r.data.decode().lower()
    assert db.get_icp(conn, b)["name"] == "Beta"            # rename rejected


# --- F5 XLSX honors status -------------------------------------------------

def test_export_xlsx_honors_status(conn, tmp_path):
    from openpyxl import load_workbook

    from prospector import export
    icp_id = _icp(conn)
    for name, score, status in [("QualCo", 90, "qualified"), ("NewCo", 80, "new")]:
        cid = db.upsert_company(conn, {"name": name, "source": "t"})
        db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": score,
                              "status": status})
    path = str(tmp_path / "out.xlsx")
    export.export_xlsx(conn, path, status="qualified")
    ws = load_workbook(path).active
    companies = [r[0] for r in ws.iter_rows(min_row=2, values_only=True)]
    assert "QualCo" in companies
    assert "NewCo" not in companies


# --- F6 limit clamp --------------------------------------------------------

def test_icp_run_clamps_limit(conn, monkeypatch):
    icp_id = _icp(conn)
    seen = {}
    monkeypatch.setattr("prospector.jobs.start_job",
                        lambda kind, **k: seen.update(k.get("params") or {}) or 1)
    _client().post(f"/icp/{icp_id}/run", data={"kind": "detect", "limit": "99999"})
    assert seen["limit"] == 100
    seen.clear()
    _client().post(f"/icp/{icp_id}/run", data={"kind": "detect", "limit": "-5"})
    assert seen["limit"] == 1


# --- F7 delete blocked by campaign ----------------------------------------

def test_delete_icp_blocked_by_campaign(conn):
    icp_id = _icp(conn)
    db.upsert_campaign(conn, "C1", icp_id=icp_id)
    assert db.delete_icp(conn, icp_id) is False
    assert db.get_icp(conn, icp_id) is not None


# --- F8 busy_timeout -------------------------------------------------------

def test_init_db_sets_busy_timeout(conn):
    assert conn.execute("PRAGMA busy_timeout").fetchone()[0] >= 30000


# --- F9 CSRF ---------------------------------------------------------------

def test_cross_origin_post_rejected(conn):
    icp_id = _icp(conn)
    r = _client().post(f"/icp/{icp_id}/activate",
                       headers={"Origin": "http://evil.example"})
    assert r.status_code == 403


def test_same_origin_and_headerless_post_allowed(conn):
    icp_id = _icp(conn)
    # no Origin/Referer (curl, server-to-server, test client) -> allowed
    r = _client().post(f"/icp/{icp_id}/activate")
    assert r.status_code in (301, 302)
