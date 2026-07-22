"""In-process background job runner for the web dashboard.

The value engine (detect/score/enrich/draft) can run for minutes; doing that
inside a Flask request would block the worker and time out the browser. Instead
we persist a job row and run the work in a daemon thread that opens its OWN
sqlite connection (connections are not shareable across threads). The browser
polls ``/jobs/<id>``; the row is the durable source of truth, so even a restart
shows the last outcome.

Anti-stampede: a job of the same ``(kind, icp_id)`` already running is returned
as-is rather than launched again, so an impatient double-click does not double
hit the shared SearXNG limiter.

The runner is fail-soft: any engine error is recorded on the job as 'error' and
never propagates out (a background thread that raised would die silently and
leave the row stuck on 'running').
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from datetime import datetime, timezone

from . import config, db

log = logging.getLogger("prospector.jobs")

VALID_KINDS = ("run", "detect", "enrich", "followups", "find_people", "re_enrich")

# Serializes the check-then-insert in start_job so two concurrent web requests
# cannot both pass the active_job() check and launch duplicate sweeps. The jobs
# partial-unique index also backstops icp-keyed kinds, but followups uses a NULL
# icp_id (NULLs are distinct in a UNIQUE index), so this lock is its real guard.
_start_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Engine dispatch (one job kind -> the matching pipeline entrypoint)
# ---------------------------------------------------------------------------
def _dispatch(conn, kind: str, icp_cfg: dict, icp_id: int | None, params: dict,
              *, search_fn, fetch_fn) -> dict:
    """Run the engine work for one job kind and return its stats dict."""
    limit = int(params.get("limit", 20) or 20)
    if kind == "detect":
        from .signals import registry
        return registry.run_all(conn, icp_cfg, search_fn=search_fn,
                                fetch_fn=fetch_fn, limit=limit,
                                kinds=params.get("kinds") or None)
    if kind == "enrich":
        from . import enrich as enrich_mod, people, pipeline
        stats = enrich_mod.run_enrichment(
            conn, icp_cfg, search_fn=search_fn, fetch_fn=fetch_fn, limit=limit,
            resolve_website_fn=lambda n: people.resolve_company_website(
                n, search_fn=search_fn, fetch_fn=fetch_fn),
        )
        stats["rescore"] = pipeline.rescore(conn, icp_cfg, icp_id)
        return stats
    if kind == "find_people":
        from . import people
        return people.find_people(conn, icp_cfg, icp_id, search_fn=search_fn,
                                  fetch_fn=fetch_fn, limit=limit)
    if kind == "re_enrich":
        from . import enrich as enrich_mod, people, pipeline
        stats = enrich_mod.re_enrich_contacts(
            conn, search_fn=search_fn, fetch_fn=fetch_fn,
            resolve_website_fn=lambda n: people.resolve_company_website(
                n, search_fn=search_fn, fetch_fn=fetch_fn),
            limit=max(1, min(limit, 200)),
        )
        stats["rescore"] = pipeline.rescore(conn, icp_cfg, icp_id)
        return stats
    if kind == "followups":
        from . import campaign, sequences
        return sequences.run_followups(conn, learnings=campaign.current_learnings(conn))
    if kind == "run":
        from . import campaign, pipeline
        learn = campaign.current_learnings(conn)
        return pipeline.run(
            conn, icp_cfg, icp_id=icp_id, search_fn=search_fn, fetch_fn=fetch_fn,
            limit=limit, do_enrich=not params.get("no_enrich"),
            draft=not params.get("no_draft"),
            channel=params.get("channel", "email"), learnings=learn,
        )
    raise ValueError(f"unknown job kind: {kind}")


# ---------------------------------------------------------------------------
# Synchronous core (testable without threads)
# ---------------------------------------------------------------------------
def run_job_sync(conn, job_id: int, *, search_fn=None, fetch_fn=None) -> dict:
    """Execute one job to completion on THIS connection.

    Flips status queued -> running -> done/error and stores the engine stats.
    Never raises on an engine failure (records 'error' instead); returns the
    stats dict ({} on error). Raises only if the job row itself is missing.
    """
    if search_fn is None:
        from . import search as search_mod
        search_fn = search_mod.search
    if fetch_fn is None:
        from . import scrape
        fetch_fn = scrape.fetch_text

    job = db.get_job(conn, job_id)
    if not job:
        raise ValueError(f"job {job_id} not found")

    db.update_job(conn, job_id, status="running", started_at=_now())
    try:
        icp_id = job.get("icp_id")
        icp_rec = db.get_icp(conn, icp_id) if icp_id else None
        if icp_id and not icp_rec:
            raise ValueError(f"ICP {icp_id} not found")
        icp_cfg: dict = {}
        if icp_rec:
            icp_cfg = dict(icp_rec["config"])
            icp_cfg["name"] = icp_rec["name"]
        stats = _dispatch(conn, job["kind"], icp_cfg, icp_id,
                          job.get("params") or {}, search_fn=search_fn,
                          fetch_fn=fetch_fn)
        db.update_job(conn, job_id, status="done", stats=stats, finished_at=_now())
        return stats
    except Exception as e:  # noqa: BLE001 - a job failure is data, not a crash
        log.warning("job %s (%s) failed: %s", job_id, job.get("kind"), e)
        db.update_job(conn, job_id, status="error",
                      error=f"{type(e).__name__}: {e}"[:500], finished_at=_now())
        return {}


# ---------------------------------------------------------------------------
# Background launcher
# ---------------------------------------------------------------------------
def _thread_target(job_id: int, db_path: str, search_fn, fetch_fn) -> None:
    try:
        conn = db.init_db(db_path)
    except Exception as e:  # noqa: BLE001 - opening the db must not kill the thread silently
        log.warning("job %s could not open db: %s", job_id, type(e).__name__)
        # Flip the row out of 'queued' NOW (on a throwaway connection) so a
        # transient open failure does not wedge active_job() + the partial unique
        # index for this (kind,icp) until the next serve restart. The startup
        # reaper is the backstop if even this best-effort write fails.
        try:
            c2 = db.init_db(db_path)
            db.update_job(c2, job_id, status="error",
                          error=f"could not open db: {type(e).__name__}",
                          finished_at=_now())
            c2.close()
        except Exception:  # noqa: BLE001 - best effort; reaper covers the rest
            pass
        return
    try:
        run_job_sync(conn, job_id, search_fn=search_fn, fetch_fn=fetch_fn)
    finally:
        conn.close()


def start_job(kind: str, *, icp_id: int | None = None, params: dict | None = None,
              search_fn=None, fetch_fn=None, db_path: str | None = None) -> int:
    """Create a job row and run it in a daemon thread. Returns the job id.

    Anti-stampede: if a job of the same ``(kind, icp_id)`` is already running,
    return its id instead of starting a second one.
    """
    if kind not in VALID_KINDS:
        raise ValueError(f"unknown job kind: {kind}")
    db_path = db_path or config.DB_PATH

    conn = db.init_db(db_path)
    try:
        # Single-flight: serialize the check-then-insert so concurrent requests
        # cannot both launch (covers followups, whose NULL icp_id the unique
        # index does not constrain).
        with _start_lock:
            active = db.active_job(conn, kind, icp_id)
            if active:
                return active["id"]
            try:
                job_id = db.create_job(conn, kind, icp_id=icp_id, params=params)
            except sqlite3.IntegrityError:
                # Lost a cross-process race: the partial unique index rejected a
                # concurrent duplicate. Return the job that won.
                active = db.active_job(conn, kind, icp_id)
                if active:
                    return active["id"]
                raise
    finally:
        conn.close()

    t = threading.Thread(
        target=_thread_target, args=(job_id, db_path, search_fn, fetch_fn),
        name=f"prospector-job-{job_id}", daemon=True,
    )
    t.start()
    return job_id
