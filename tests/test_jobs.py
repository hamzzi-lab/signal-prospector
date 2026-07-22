"""Background job runner (P0.1): run the engine self-serve from the browser.

The value engine (detect/score/enrich/draft) takes minutes; running it inside a
Flask request would block the worker and time out the tab. These tests pin the
contract of the persisted ``jobs`` table + the ``prospector.jobs`` runner:

  * a job row round-trips (kind/icp/params/status), with JSON params/stats;
  * ``run_job_sync`` dispatches by kind, flips status queued->running->done, and
    stores the engine stats (fully offline via an injected empty search_fn);
  * a failing job is recorded as 'error' (never raises out of the runner);
  * ``start_job`` runs the work in a daemon thread and the row reaches 'done';
  * a same-kind+icp job already running is not double-started (anti-stampede).
"""

from __future__ import annotations

import time

import pytest

from prospector import db, icp as icp_mod


@pytest.fixture
def seeded(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", titles=["CEO"], industries=["real estate"],
                              geos=["Saudi Arabia"])
    icp_id = db.upsert_icp(conn, cfg["name"], cfg)
    return conn, icp_id, dbpath


def _empty_search(query, **kwargs):
    """Offline search_fn: detectors find nothing, the run stays fast and network-free."""
    return []


# ---------------------------------------------------------------------------
# DB layer
# ---------------------------------------------------------------------------

def test_create_and_get_job_roundtrips(seeded):
    conn, icp_id, _ = seeded
    jid = db.create_job(conn, "detect", icp_id=icp_id, params={"limit": 5})
    assert isinstance(jid, int) and jid > 0
    job = db.get_job(conn, jid)
    assert job["kind"] == "detect"
    assert job["icp_id"] == icp_id
    assert job["status"] == "queued"
    assert job["params"] == {"limit": 5}          # JSON-decoded
    assert job["stats"] in (None, {})             # not set yet


def test_update_job_persists_status_and_stats(seeded):
    conn, icp_id, _ = seeded
    jid = db.create_job(conn, "run", icp_id=icp_id)
    db.update_job(conn, jid, status="done", stats={"detect": {"total_found": 0}})
    job = db.get_job(conn, jid)
    assert job["status"] == "done"
    assert job["stats"] == {"detect": {"total_found": 0}}


def test_latest_job_returns_most_recent(seeded):
    conn, icp_id, _ = seeded
    a = db.create_job(conn, "detect", icp_id=icp_id)
    b = db.create_job(conn, "run", icp_id=icp_id)
    latest = db.latest_job(conn)
    assert latest["id"] == b
    # filtered by kind
    assert db.latest_job(conn, kind="detect")["id"] == a


def test_running_job_guard_finds_active(seeded):
    conn, icp_id, _ = seeded
    jid = db.create_job(conn, "detect", icp_id=icp_id)
    assert db.running_job(conn, "detect", icp_id) is None   # queued, not running yet
    db.update_job(conn, jid, status="running")
    found = db.running_job(conn, "detect", icp_id)
    assert found and found["id"] == jid
    # a different kind is independent
    assert db.running_job(conn, "run", icp_id) is None


# ---------------------------------------------------------------------------
# Synchronous runner core
# ---------------------------------------------------------------------------

def test_run_job_sync_detect_flips_status_and_stores_stats(seeded):
    conn, icp_id, _ = seeded
    from prospector import jobs
    jid = db.create_job(conn, "detect", icp_id=icp_id, params={"limit": 5})
    stats = jobs.run_job_sync(conn, jid, search_fn=_empty_search)
    job = db.get_job(conn, jid)
    assert job["status"] == "done"
    assert job["started_at"] and job["finished_at"]
    # detect stats shape from registry.run_all
    assert "total_found" in stats or "detectors" in stats
    assert job["stats"] == stats


def test_run_job_sync_find_people_kind_completes(seeded):
    conn, icp_id, _ = seeded
    from prospector import jobs
    assert "find_people" in jobs.VALID_KINDS

    def people_search(query, **kwargs):
        if "linkedin.com/in" in query:
            return [{"url": "https://sa.linkedin.com/in/ahmed",
                     "title": "Ahmed Al-Rashid - CEO - ACME Holding | LinkedIn",
                     "description": "CEO at ACME Holding. Riyadh."}]
        return []  # no website -> offline, email 'unknown'

    jid = db.create_job(conn, "find_people", icp_id=icp_id, params={"limit": 5})
    stats = jobs.run_job_sync(conn, jid, search_fn=people_search)
    job = db.get_job(conn, jid)
    assert job["status"] == "done"
    assert stats.get("found", 0) >= 1
    assert any(c["name"] == "Ahmed Al-Rashid"
               for c in conn.execute("SELECT name FROM contacts").fetchall())


def test_run_job_sync_re_enrich_kind_completes(seeded):
    conn, icp_id, _ = seeded
    from prospector import jobs
    assert "re_enrich" in jobs.VALID_KINDS
    # a people-first contact with no email + company with no website
    cid = db.upsert_company(conn, {"name": "Kinan", "source": "people_search"})
    db.upsert_contact(conn, {"company_id": cid, "name": "Rami Tayyib",
                             "email": None, "email_status": "unknown"})
    jid = db.create_job(conn, "re_enrich", icp_id=icp_id, params={"limit": 10})
    # offline: no website resolvable -> completes cleanly, fabricates nothing
    stats = jobs.run_job_sync(conn, jid, search_fn=_empty_search)
    assert db.get_job(conn, jid)["status"] == "done"
    assert "processed" in stats


def test_run_job_sync_run_kind_completes(seeded):
    conn, icp_id, _ = seeded
    from prospector import jobs
    jid = db.create_job(conn, "run", icp_id=icp_id, params={"limit": 3})
    jobs.run_job_sync(conn, jid, search_fn=_empty_search)
    job = db.get_job(conn, jid)
    assert job["status"] == "done"
    # pipeline.run records its top-level icp echo
    assert job["stats"].get("icp") == "KSA RE"


def test_run_job_sync_records_error_without_raising(seeded):
    conn, icp_id, _ = seeded
    from prospector import jobs
    # icp_id that does not exist -> dispatch cannot resolve the ICP -> error path
    jid = db.create_job(conn, "detect", icp_id=999999, params={})
    # must not raise out of the runner
    jobs.run_job_sync(conn, jid, search_fn=_empty_search)
    job = db.get_job(conn, jid)
    assert job["status"] == "error"
    assert job["error"]
    assert job["finished_at"]


# ---------------------------------------------------------------------------
# Background thread + anti-stampede
# ---------------------------------------------------------------------------

def test_start_job_runs_in_background_to_done(seeded):
    conn, icp_id, dbpath = seeded
    from prospector import jobs
    jid = jobs.start_job("detect", icp_id=icp_id, params={"limit": 3},
                         search_fn=_empty_search, db_path=dbpath)
    assert isinstance(jid, int)
    # poll the row (the thread uses its own connection to the same file)
    deadline = time.time() + 15
    status = None
    while time.time() < deadline:
        status = db.get_job(conn, jid)["status"]
        if status in ("done", "error"):
            break
        time.sleep(0.1)
    assert status == "done"


def test_start_job_does_not_double_start_running_kind(seeded):
    conn, icp_id, dbpath = seeded
    from prospector import jobs
    # simulate an already-running job of the same kind+icp
    running = db.create_job(conn, "detect", icp_id=icp_id)
    db.update_job(conn, running, status="running")
    before = len(db.list_jobs(conn))
    jid = jobs.start_job("detect", icp_id=icp_id, params={"limit": 3},
                         search_fn=_empty_search, db_path=dbpath)
    # returns the already-running job, creates no new row
    assert jid == running
    assert len(db.list_jobs(conn)) == before


def test_thread_target_marks_error_on_transient_db_open_failure(monkeypatch, tmp_path):
    """A TRANSIENT db-open failure inside the job thread (e.g. a lock storm) must
    flip the job to 'error', not leave it stuck 'queued' (which would block all
    future jobs of that kind+icp via the anti-stampede guard until a restart)."""
    import sqlite3
    from prospector import jobs
    dbpath = str(tmp_path / "g.db")
    conn = db.init_db(dbpath)
    icp_id = db.upsert_icp(conn, "X", {"titles": []})
    job_id = db.create_job(conn, "detect", icp_id=icp_id)

    real_init = db.init_db
    calls = {"n": 0}

    def flaky_init(path):
        calls["n"] += 1
        if calls["n"] == 1:                    # the thread's first open fails
            raise sqlite3.OperationalError("database is locked")
        return real_init(path)                 # the error-marking fallback succeeds

    monkeypatch.setattr(jobs.db, "init_db", flaky_init)
    jobs._thread_target(job_id, dbpath, None, None)

    job = db.get_job(conn, job_id)
    assert job["status"] == "error"
    assert "could not open db" in (job["error"] or "")
