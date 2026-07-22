"""Deep signal extraction (P3.4).

Detectors extract entities from SERP snippets only, to bound LLM cost. That
leaves the highest-value signals thin: "Acme raises funding" with no amount, no
date, no named decision-maker. This pass fetches the FULL article body for the
top-N un-deepened signals (free-first via the injected ``fetch_fn`` =
``scrape.fetch_text``), then runs one focused LLM extraction over that grounded
text to fill what the snippet could not carry. The richer summary feeds a more
specific outreach draft, and a named decision-maker becomes a linked contact.

Google News RSS signals carry opaque ``news.google.com/rss/articles/...`` wrapper
URLs; those are resolved to the real source URL first (free, via scrape), so the
LLM sees the actual article rather than a consent page.

Cost is bounded three ways: only high-value kinds with a known company, ranked +
capped at ``limit``, and the ``deepened_at`` marker is set ONLY once the LLM has
actually run on real article text. The marker therefore distinguishes "the LLM
ran (confirmed or not)" -> mark, cost-bound -> from "no usable text obtained"
(resolution throttled, fetch failed, LLM unavailable) -> leave PENDING for a cheap
retry next run. This was tuned against live datacenter-IP throttling, where naively
marking on every attempt permanently forfeited the highest-value signals.

Never fabricates: facts are applied ONLY when the fetched article is about the
signal's OWN company (an aggregator/roundup body about a different company is
treated like an unconfirming article); dates are enrich-only and must not be in
the future; the decision-maker must look like a person.

Residuals (accepted): (1) a permanently dead URL or dead GNews decoder is retried
each run at the cost of one fetch/resolve attempt (no LLM cost, bounded by the
small number of high-value signals). (2) Concurrency: at-most-once holds per
sequential run; two processes firing in the same minute could double-spend a few
LLM calls. Both mirror the existing ``messages(lead_id, step)`` residual.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Callable

from .. import config, db, llm, scrape
from . import base
from .extract import _KIND_DESC

log = logging.getLogger("prospector.signals.deepen")

# Kinds whose value lives in the article body (amount / quote / exact date /
# named exec), not the headline. post/competitor engagement and generic hiring
# rarely gain from a full fetch, so they are excluded to save budget.
DEEPEN_KINDS = ("funding", "leadership_change", "expansion", "tech_adoption", "news")

_MAX_BODY_CHARS = 6000   # truncate the article body to bound tokens/cost
_MIN_BODY_CHARS = 200    # below this the fetch likely failed (paywall/consent)


def _llm_disabled() -> bool:
    return os.environ.get("PROSPECTOR_LLM_EXTRACT", "1") in ("0", "false", "no")


def _looks_like_person(name: str | None) -> bool:
    n = (name or "").strip()
    if not n:
        return False
    words = n.split()
    return 2 <= len(words) <= 4 and all(w[:1].isalpha() for w in words)


def deep_extract(text: str, *, kind: str, icp: dict, company: str | None = None) -> dict | None:
    """One focused LLM pass over the full article body.

    Returns ``{company, summary, date, person, person_title}`` with only the facts
    present in the TEXT, or None when the LLM is unavailable or the article does
    not actually describe the event (so the caller never fabricates). ``company``
    is the signal's KNOWN company; it anchors the prompt and is echoed back so the
    caller can verify the article is really about that company before trusting it.
    """
    if not config.have_llm() or _llm_disabled() or not text:
        return None
    body = text.strip()[:_MAX_BODY_CHARS]
    event = _KIND_DESC.get(kind, kind)
    who = f"the company '{company}'" if company else "the company"
    prompt = (
        f"Read the article text below. It is the claimed source for a '{kind}' "
        f"buying signal about {who}: an event where {event}.\n\n"
        f"Extract ONLY facts stated in the text:\n"
        f"- company: the organization the event is actually about (as named in the "
        f"text). This may differ from '{company}' if the link points to a roundup or "
        f"a different story.\n"
        f"- summary: one concise factual sentence with the concrete specifics the "
        f"text gives (amount, round, what/where, who). No dashes. No speculation.\n"
        f"- date: the event's ISO date (YYYY-MM-DD) if the text states one, else null.\n"
        f"- person: the named decision-maker central to the event (e.g. the quoted "
        f"CEO/CxO/founder), else null.\n"
        f"- person_title: that person's role, else null.\n"
        f"- confirmed: true ONLY if the text genuinely describes this '{kind}' event. "
        f"false for paywalls, consent pages, listicles, or unrelated content.\n\n"
        f"ARTICLE:\n{body}\n\n"
        f'Return JSON: {{"company":str|null,"summary":str|null,"date":str|null,'
        f'"person":str|null,"person_title":str|null,"confirmed":bool}}'
    )
    try:
        data = llm.json_complete(prompt, max_tokens=400, temperature=0.0)
    except Exception as e:  # noqa: BLE001
        log.warning("deep_extract failed kind=%s: %s", kind, type(e).__name__)
        return None
    if not isinstance(data, dict) or not data.get("confirmed"):
        return None
    summary = (data.get("summary") or "").strip() or None
    if not summary:
        return None
    return {
        "company": (data.get("company") or "").strip() or None,
        "summary": summary,
        "date": (data.get("date") or "").strip() or None,
        "person": (data.get("person") or "").strip() or None,
        "person_title": (data.get("person_title") or "").strip() or None,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _today_iso() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def deepen_signals(
    conn,
    icp: dict,
    *,
    fetch_fn: Callable[[str], str | None] | None,
    deep_extract_fn: Callable[..., dict | None] | None = None,
    resolve_fn: Callable[[str], str | None] | None = None,
    limit: int = 5,
    kinds: tuple[str, ...] | list[str] = DEEPEN_KINDS,
) -> dict:
    """Resolve + fetch + re-extract the top-N un-deepened high-value signals.

    ``fetch_fn(url) -> text|None`` is the free-first body fetch (scrape.fetch_text).
    ``resolve_fn(url) -> url|None`` resolves a Google News wrapper to its source
    URL (defaults to scrape.resolve_gnews_url; injected in tests). ``deep_extract_fn``
    defaults to :func:`deep_extract`; injected in tests. Returns
    ``{deepened, fetched, enriched, pending}`` counts where ``deepened`` is the
    number the LLM actually ran on (and thus marked) and ``pending`` is the number
    left un-marked for a cheap retry (no usable text obtained).
    """
    empty = {"deepened": 0, "fetched": 0, "enriched": 0, "pending": 0}
    if fetch_fn is None:
        return empty
    # LLM unavailable -> bail BEFORE touching any row, so the one-shot deepened_at
    # marker is never burned on the highest-value signals (they stay pending for
    # when the LLM returns). An injected deep_extract_fn (tests) is always "available".
    if deep_extract_fn is None and (not config.have_llm() or _llm_disabled()):
        return {**empty, "skipped": "llm_unavailable"}
    extract = deep_extract_fn or deep_extract
    resolve = resolve_fn or scrape.resolve_gnews_url
    rows = db.list_undeepened_signals(conn, kinds=kinds, limit=limit)

    deepened = fetched = enriched = pending = 0
    for sig in rows:
        sid = sig["id"]
        url = sig["url"]
        resolved_url = None
        # A Google News wrapper has no article text; resolve it to the source URL
        # first. If resolution fails (throttle / format change) leave the signal
        # PENDING for retry rather than feeding the LLM a consent page.
        if scrape._is_gnews_url(url):
            try:
                real = resolve(url)
            except Exception as e:  # noqa: BLE001 - resolution must never raise
                log.debug("deepen resolve failed %s: %s", url, type(e).__name__)
                real = None
            if not real:
                pending += 1
                continue
            url = real
            resolved_url = real   # persist the real publisher URL (see below)
        try:
            text = fetch_fn(url)
        except Exception as e:  # noqa: BLE001 - a fetch blow-up must not stop the pass
            log.debug("deepen fetch failed %s: %s", url, type(e).__name__)
            text = None
        if not (text and len(text.strip()) >= _MIN_BODY_CHARS):
            pending += 1   # no usable body (no LLM cost spent) -> retry next run
            continue
        fetched += 1
        co = db.get_company(conn, sig["company_id"]) if sig.get("company_id") else None
        company_name = (co or {}).get("name")
        updates: dict[str, Any] = {"deepened_at": _now()}
        # Persist the resolved publisher URL so the dashboard 'source' link + CSV
        # export point at the real article, not the opaque GNews redirect stub.
        if resolved_url:
            updates["url"] = resolved_url
        facts = extract(text, kind=sig["kind"], icp=icp, company=company_name)
        if facts and _apply_facts(conn, sig, facts, updates, company_name):
            enriched += 1
        try:
            db.update_signal(conn, sid, **updates)   # LLM ran -> mark (cost-bound)
        except sqlite3.IntegrityError:
            # UNIQUE(kind,url): another signal already holds this resolved url.
            # Keep the deepened facts, drop the colliding url.
            updates.pop("url", None)
            db.update_signal(conn, sid, **updates)
        deepened += 1
    return {"deepened": deepened, "fetched": fetched, "enriched": enriched, "pending": pending}


def _apply_facts(conn, sig: dict, facts: dict, updates: dict, company_name: str | None) -> bool:
    """Stage grounded facts onto ``updates`` and link a decision-maker. Returns
    True if anything was improved.

    GROUNDING GATE: facts are applied ONLY when the article's extracted company
    matches the signal's known company. The signal/company link was made from the
    SERP snippet; the body may be a different (aggregator/roundup) story. A
    mismatch is treated like an unconfirming article: nothing is written, so we
    never overwrite a summary or attach a contact from the wrong company.
    """
    known = (company_name or "").strip()
    extracted = (facts.get("company") or "").strip()
    if not known or not extracted or db.normalize_name(extracted) != db.normalize_name(known):
        return False

    improved = False
    summary = facts.get("summary")
    if summary and summary.strip() and summary.strip() != (sig.get("summary") or "").strip():
        updates["summary"] = summary.strip()
        improved = True
    # date is enrich-only: fill a blank, never clobber a known date, never accept
    # a future date (a buying signal is a past event; reject hallucinated dates).
    if not sig.get("signal_date"):
        d = base.parse_date(facts.get("date"))
        if d and d <= _today_iso():
            updates["signal_date"] = d
            improved = True
    # a named decision-maker becomes a linked contact (company matched above; the
    # signal must not already carry a contact)
    person = facts.get("person")
    if not sig.get("contact_id") and _looks_like_person(person):
        contact_id = db.upsert_contact(conn, {
            "company_id": sig["company_id"], "name": person.strip(),
            "title": (facts.get("person_title") or "").strip() or None,
            "source": "deepen",
        })
        if contact_id:
            updates["contact_id"] = contact_id
            improved = True
    return improved
