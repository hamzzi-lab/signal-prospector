"""Deep signal extraction (P3.4): for the top-N highest-value signals, fetch the
full article body (free-first) and re-extract grounded facts the SERP snippet was
too thin to carry (amount, exact date, the named decision-maker). The richer
summary feeds a more specific outreach draft.

Cost is bounded: only un-deepened signals of high-value kinds that have a known
company and a URL, ranked, capped at ``limit``, each processed at most once
(``deepened_at`` marker). Never fabricates: facts are applied ONLY when the
fetched article is about the signal's own company; a failed fetch, an unconfirming
article, a wrong-company article, or an unavailable LLM all leave the signal's
facts untouched.
"""

from __future__ import annotations

import pytest

from prospector import db
from prospector.signals import deepen


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


@pytest.fixture
def icp():
    return {"industries": ["real estate"], "geos": ["Saudi Arabia"],
            "keywords": ["CRM"], "competitors": []}


def _seed_signal(conn, *, kind="funding", url="https://news.example/acme-raise",
                 summary="Acme raises funding", company="Acme Developments",
                 strength=0.95, signal_date=None):
    cid = db.upsert_company(conn, {"name": company, "source": "t"}) if company else None
    sid = db.insert_signal(conn, {
        "company_id": cid, "kind": kind, "title": summary, "summary": summary,
        "url": url, "source": "news", "signal_date": signal_date, "strength": strength,
    })
    return sid, cid


def _long(text):
    """A realistic full article body (trafilatura returns hundreds of chars)."""
    return (text + " ") * 8


# --- schema migration + low-level helpers -----------------------------------

def test_signals_table_has_deepened_at_column(conn):
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(signals)")}
    assert "deepened_at" in cols


def test_safe_add_column_swallows_duplicate(conn):
    # a lost migration race (two connections both ALTER) must not raise
    conn.execute("CREATE TABLE tmpt (id INTEGER)")
    db._safe_add_column(conn, "tmpt", "c", "TEXT")
    db._safe_add_column(conn, "tmpt", "c", "TEXT")   # duplicate -> swallowed
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(tmpt)")}
    assert "c" in cols


def test_safe_add_column_reraises_other_errors(conn):
    with pytest.raises(Exception):
        db._safe_add_column(conn, "no_such_table", "c", "TEXT")


def test_update_signal_updates_allowed_fields(conn):
    sid, _ = _seed_signal(conn)
    db.update_signal(conn, sid, summary="richer", signal_date="2026-05-01",
                     deepened_at="2026-06-02T00:00:00")
    row = dict(conn.execute("SELECT * FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["summary"] == "richer"
    assert row["signal_date"] == "2026-05-01"
    assert row["deepened_at"] == "2026-06-02T00:00:00"


def test_update_signal_ignores_unknown_fields(conn):
    sid, _ = _seed_signal(conn)
    db.update_signal(conn, sid, kind="HACKED", bogus="x")
    row = dict(conn.execute("SELECT * FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["kind"] == "funding"


# --- selection --------------------------------------------------------------

def test_only_high_value_undeepened_kinds_selected(conn):
    _seed_signal(conn, kind="funding", url="u1")
    _seed_signal(conn, kind="post_engagement", url="u2")   # low value -> skip
    _seed_signal(conn, kind="news", url="u3")
    rows = db.list_undeepened_signals(conn, kinds=deepen.DEEPEN_KINDS, limit=10)
    kinds = {r["kind"] for r in rows}
    assert "funding" in kinds and "news" in kinds
    assert "post_engagement" not in kinds


def test_urlless_signals_not_selected(conn):
    db.insert_signal(conn, {"company_id": None, "kind": "funding",
                            "title": "x", "summary": "x", "url": None,
                            "source": "t", "strength": 0.9})
    rows = db.list_undeepened_signals(conn, kinds=deepen.DEEPEN_KINDS, limit=10)
    assert rows == []


def test_companyless_signals_not_selected(conn):
    # without a known company we cannot ground the article -> not deepenable
    _seed_signal(conn, kind="funding", url="u1", company=None)
    rows = db.list_undeepened_signals(conn, kinds=deepen.DEEPEN_KINDS, limit=10)
    assert rows == []


def test_selection_ordered_by_strength_then_capped(conn):
    _seed_signal(conn, kind="news", url="weak", strength=0.4)
    _seed_signal(conn, kind="funding", url="strong", strength=0.95)
    _seed_signal(conn, kind="expansion", url="mid", strength=0.8)
    rows = db.list_undeepened_signals(conn, kinds=deepen.DEEPEN_KINDS, limit=2)
    assert [r["url"] for r in rows] == ["strong", "mid"]


# --- deepen_signals behavior ------------------------------------------------

def test_deepen_enriches_thin_signal(conn, icp):
    sid, cid = _seed_signal(conn, summary="Acme raises funding")
    body = _long(
        "Acme Developments today announced it has closed a 50 million dollar "
        "Series B funding round led by Aramco Ventures. CEO Jane Doe said the "
        "capital funds expansion into new master-planned communities."
    )

    def fetch_fn(url):
        return body

    def deep_extract_fn(text, *, kind, icp, company=None):
        return {"company": "Acme Developments",
                "summary": "Acme Developments closed a 50M USD Series B led by Aramco.",
                "date": "2026-05-01", "person": "Jane Doe", "person_title": "CEO"}

    stats = deepen.deepen_signals(conn, icp, fetch_fn=fetch_fn,
                                  deep_extract_fn=deep_extract_fn, limit=5)
    assert stats["deepened"] == 1
    assert stats["enriched"] == 1
    row = dict(conn.execute("SELECT * FROM signals WHERE id=?", (sid,)).fetchone())
    assert "Series B" in row["summary"]
    assert row["signal_date"] == "2026-05-01"
    assert row["deepened_at"] is not None
    contacts = db.get_contacts(conn, cid)
    assert any(c["name"] == "Jane Doe" and c["title"] == "CEO" for c in contacts)


def test_deepen_persists_resolved_source_url(conn, icp):
    """When a Google News wrapper is resolved to the real article URL, that URL
    is persisted into signals.url so the dashboard 'source' link + CSV export
    point at the publisher, not an opaque GNews redirect stub."""
    sid, cid = _seed_signal(conn, url="https://news.google.com/rss/articles/CBMiABC",
                            summary="Acme raises funding")
    real_url = "https://www.realpublisher.com/acme-series-b"
    body = _long("Acme Developments closed a Series B led by Aramco Ventures.")

    def deep_extract_fn(text, *, kind, icp, company=None):
        return {"company": "Acme Developments",
                "summary": "Acme closed a Series B.", "date": "2026-05-01"}

    deepen.deepen_signals(conn, icp, fetch_fn=lambda u: body,
                          deep_extract_fn=deep_extract_fn,
                          resolve_fn=lambda u: real_url, limit=5)
    row = dict(conn.execute("SELECT url FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["url"] == real_url


def test_deepen_rejects_wrong_company_article(conn, icp):
    """An aggregator/roundup URL whose body is about a DIFFERENT company must not
    contaminate this signal (the headline never-fabricate bug)."""
    sid, cid = _seed_signal(conn, summary="Acme raises funding",
                            company="Acme Developments")
    body = _long("Globex Corp has closed a 100 million dollar Series C led by SoftBank. "
                 "Globex CEO John Smith commented on the milestone.")

    def deep_extract_fn(text, *, kind, icp, company=None):
        # genuinely a funding event, but for a DIFFERENT company than the signal
        return {"company": "Globex Corp",
                "summary": "Globex Corp closed a 100M USD Series C led by SoftBank.",
                "date": "2026-05-01", "person": "John Smith", "person_title": "CEO"}

    stats = deepen.deepen_signals(conn, icp, fetch_fn=lambda u: body,
                                  deep_extract_fn=deep_extract_fn)
    row = dict(conn.execute(
        "SELECT summary, signal_date, contact_id, deepened_at FROM signals WHERE id=?",
        (sid,)).fetchone())
    assert row["summary"] == "Acme raises funding"   # untouched
    assert row["signal_date"] is None
    assert row["contact_id"] is None
    assert row["deepened_at"] is not None            # attempted, cost-bound
    assert stats["enriched"] == 0
    assert db.get_contacts(conn, cid) == []          # no hallucinated contact


def test_deepen_skips_when_llm_unavailable(monkeypatch, conn, icp):
    """LLM down -> do NOT burn the one-shot marker on the highest-value signals."""
    sid, _ = _seed_signal(conn)
    monkeypatch.setattr(deepen.config, "have_llm", lambda: False)
    fetched = []
    stats = deepen.deepen_signals(
        conn, icp, fetch_fn=lambda u: (fetched.append(u), _long("x"))[1])
    assert stats["deepened"] == 0
    assert fetched == []   # no wasted fetch either
    row = dict(conn.execute("SELECT deepened_at FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["deepened_at"] is None   # still pending for when the LLM returns


def test_deepen_rejects_future_event_date(conn, icp):
    sid, _ = _seed_signal(conn, signal_date=None)
    body = _long("Acme Developments closed a Series B round to fund expansion.")

    def deep_extract_fn(text, *, kind, icp, company=None):
        return {"company": "Acme Developments",
                "summary": "Acme Developments closed a Series B round.",
                "date": "2099-12-31", "person": None, "person_title": None}

    deepen.deepen_signals(conn, icp, fetch_fn=lambda u: body, deep_extract_fn=deep_extract_fn)
    row = dict(conn.execute("SELECT signal_date, summary FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["signal_date"] is None              # future date rejected
    assert "Series B" in row["summary"]            # grounded summary still applied


def test_deepen_is_idempotent(conn, icp):
    _seed_signal(conn)
    fetch_fn = lambda u: _long("full body text long enough to extract from.")
    extract = lambda t, *, kind, icp, company=None: {
        "company": "Acme Developments", "summary": "richer fact.", "date": None,
        "person": None, "person_title": None}
    first = deepen.deepen_signals(conn, icp, fetch_fn=fetch_fn, deep_extract_fn=extract)
    second = deepen.deepen_signals(conn, icp, fetch_fn=fetch_fn, deep_extract_fn=extract)
    assert first["deepened"] == 1
    assert second["deepened"] == 0  # nothing left to deepen


def test_deepen_respects_limit(conn, icp):
    for i in range(3):
        _seed_signal(conn, url=f"u{i}", strength=0.9)
    calls = []
    fetch_fn = lambda u: (calls.append(u), _long("a realistic full article body sentence"))[1]
    extract = lambda t, *, kind, icp, company=None: None   # LLM ran, did not confirm
    stats = deepen.deepen_signals(conn, icp, fetch_fn=fetch_fn,
                                  deep_extract_fn=extract, limit=2)
    assert stats["deepened"] == 2     # LLM ran on 2 (selection capped at limit)
    assert len(calls) == 2


def test_deepen_never_fabricates_on_unconfirming_article(conn, icp):
    sid, _ = _seed_signal(conn, summary="Acme raises funding", signal_date=None)
    fetch_fn = lambda u: _long("An unrelated cookie-consent page with no funding facts.")
    extract = lambda t, *, kind, icp, company=None: None   # LLM could not confirm
    stats = deepen.deepen_signals(conn, icp, fetch_fn=fetch_fn, deep_extract_fn=extract)
    row = dict(conn.execute("SELECT * FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["summary"] == "Acme raises funding"   # untouched
    assert row["signal_date"] is None
    assert row["deepened_at"] is not None            # marked attempted (cost bound)
    assert stats["enriched"] == 0


def test_deepen_leaves_signal_pending_when_fetch_fails(conn, icp):
    """No usable article text (fetch/resolve failed, e.g. datacenter throttling) =>
    no LLM cost spent => leave the signal PENDING (deepened_at NULL) for a cheap
    retry next run, rather than burning the one-shot marker on a transient failure."""
    sid, _ = _seed_signal(conn)
    extract_calls = []

    def fetch_fn(url):
        return None   # fetch cascade failed (transient)

    def deep_extract_fn(text, *, kind, icp, company=None):
        extract_calls.append(text)
        return {"company": "Acme Developments", "summary": "should not happen"}

    stats = deepen.deepen_signals(conn, icp, fetch_fn=fetch_fn,
                                  deep_extract_fn=deep_extract_fn)
    assert extract_calls == []          # no LLM call without text
    assert stats["pending"] == 1
    assert stats["deepened"] == 0
    row = dict(conn.execute("SELECT deepened_at, summary FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["deepened_at"] is None       # pending: retried next run
    assert row["summary"] == "Acme raises funding"


def test_deepen_leaves_unresolved_gnews_pending(conn, icp):
    """A Google News wrapper URL that cannot be resolved (throttle/format change)
    is left pending, not marked, and never fed to the LLM as a consent page."""
    sid, _ = _seed_signal(conn, url="https://news.google.com/rss/articles/CBMiABC?oc=5")
    fetch_calls, extract_calls = [], []

    stats = deepen.deepen_signals(
        conn, icp,
        fetch_fn=lambda u: (fetch_calls.append(u), _long("body"))[1],
        deep_extract_fn=lambda t, *, kind, icp, company=None: (extract_calls.append(t), None)[1],
        resolve_fn=lambda u: None,   # resolution failed (e.g. throttled)
    )
    assert fetch_calls == [] and extract_calls == []   # never fetched/LLM'd the wrapper
    assert stats["pending"] == 1 and stats["deepened"] == 0
    row = dict(conn.execute("SELECT deepened_at FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["deepened_at"] is None   # pending for retry


def test_deepen_resolves_gnews_then_fetches_real_article(conn, icp):
    sid, cid = _seed_signal(conn, url="https://news.google.com/rss/articles/CBMiZZZ?oc=5",
                            summary="Acme raises funding")
    real = "https://disruptafrica.com/acme-series-b/"
    fetched = []

    def fetch_fn(url):
        fetched.append(url)
        return _long("Acme Developments closed a Series B led by Aramco Ventures.")

    def deep_extract_fn(text, *, kind, icp, company=None):
        return {"company": "Acme Developments",
                "summary": "Acme Developments closed a Series B led by Aramco Ventures.",
                "date": None, "person": None, "person_title": None}

    stats = deepen.deepen_signals(conn, icp, fetch_fn=fetch_fn,
                                  deep_extract_fn=deep_extract_fn,
                                  resolve_fn=lambda u: real)
    assert fetched == [real]            # fetched the resolved article, not the wrapper
    assert stats["enriched"] == 1
    row = dict(conn.execute("SELECT summary FROM signals WHERE id=?", (sid,)).fetchone())
    assert "Series B" in row["summary"]


def test_deepen_does_not_overwrite_existing_date(conn, icp):
    sid, _ = _seed_signal(conn, signal_date="2026-01-01")
    body = _long("Acme Developments closed a Series B round on a later date.")
    extract = lambda t, *, kind, icp, company=None: {
        "company": "Acme Developments", "summary": "Acme Developments closed a Series B.",
        "date": "2026-03-15", "person": None, "person_title": None}
    deepen.deepen_signals(conn, icp, fetch_fn=lambda u: body, deep_extract_fn=extract)
    row = dict(conn.execute("SELECT signal_date FROM signals WHERE id=?", (sid,)).fetchone())
    assert row["signal_date"] == "2026-01-01"   # enrich-only, never clobber


def test_deepen_no_fetch_fn_is_noop(conn, icp):
    _seed_signal(conn)
    stats = deepen.deepen_signals(conn, icp, fetch_fn=None)
    assert stats["deepened"] == 0


def test_pipeline_runs_deepen_between_detect_and_score(monkeypatch, conn, icp):
    """pipeline.run wires deepen in: a thin funding signal is enriched before the
    draft stage would consume it. Detect/enrich/draft disabled to isolate."""
    from prospector import pipeline

    sid, cid = _seed_signal(conn, summary="Acme raises funding")
    body = _long(
        "Acme Developments has closed a 50 million dollar Series B led by Aramco "
        "Ventures to fund expansion across the Kingdom. CEO Jane Doe commented."
    )
    monkeypatch.setattr(deepen.config, "have_llm", lambda: True)
    monkeypatch.setattr(deepen.llm, "json_complete", lambda *a, **k: {
        "confirmed": True, "company": "Acme Developments",
        "summary": "Acme Developments closed a 50M USD Series B led by Aramco Ventures.",
        "date": "2026-05-01", "person": "Jane Doe", "person_title": "CEO"})

    stats = pipeline.run(
        conn, icp, search_fn=lambda *a, **k: [],
        fetch_fn=lambda u, **k: body,
        detect=False, do_enrich=False, draft=False, deepen=True, deepen_limit=5,
    )
    assert stats["deepen"]["enriched"] == 1
    row = dict(conn.execute("SELECT summary FROM signals WHERE id=?", (sid,)).fetchone())
    assert "Series B" in row["summary"]
