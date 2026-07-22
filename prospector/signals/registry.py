"""Detector registry — runs every signal detector with the injected free fns.

Detectors are loaded defensively: a detector module that fails to import (e.g. a
missing optional dep) is skipped with a warning rather than killing the run.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Callable

from .. import db
from .base import persist_signals

log = logging.getLogger("prospector.signals.registry")


def _load_detectors() -> list:
    detectors = []
    for modname in ("funding", "jobchange", "hiring", "tech_adoption", "social", "news"):
        try:
            mod = __import__(f"prospector.signals.{modname}", fromlist=["detector"])
            det = getattr(mod, "detector", None)
            if det is not None:
                detectors.append(det)
            else:
                log.warning("module %s has no `detector`", modname)
        except Exception as e:  # noqa: BLE001
            log.warning("could not load detector %s: %s", modname, type(e).__name__)
    return detectors


ALL_DETECTORS = _load_detectors()


def run_all(
    conn,
    icp: dict,
    *,
    search_fn: Callable[..., Any],
    fetch_fn: Callable[..., Any] | None = None,
    limit: int = 20,
    kinds: list[str] | None = None,
) -> dict:
    """Run all detectors, persist signals, return per-detector stats.

    ``kinds`` optionally filters by detector ``name`` or ``kind``.
    """
    started = datetime.now(timezone.utc).isoformat()
    per: dict[str, dict] = {}
    total_found = total_persisted = 0
    for det in ALL_DETECTORS:
        name = getattr(det, "name", det.__class__.__name__)
        if kinds and name not in kinds and getattr(det, "kind", None) not in kinds:
            continue
        try:
            signals = det.detect(icp, search_fn=search_fn, fetch_fn=fetch_fn, limit=limit) or []
        except Exception as e:  # noqa: BLE001
            log.warning("detector %s raised: %s", name, type(e).__name__)
            per[name] = {"found": 0, "persisted": 0, "error": type(e).__name__}
            continue
        res = persist_signals(conn, signals)
        per[name] = {"found": len(signals), "persisted": res["signals_persisted"],
                     "companies": res["companies_touched"]}
        total_found += len(signals)
        total_persisted += res["signals_persisted"]
    stats = {"detectors": per, "total_found": total_found, "total_persisted": total_persisted}
    db.record_run(conn, "detect", started, stats)
    return stats
