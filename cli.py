#!/usr/bin/env python3
"""Prospector command-line surface.

Examples:
    prospector selfcheck
    prospector onboard https://acme.com --save        # draft an ICP from a website
    prospector init-icp "KSA RE developers" --titles "CEO,Managing Director" \
        --industries "real estate,proptech" --geos "Saudi Arabia,Riyadh" \
        --keywords "off-plan,residential" --competitors "ROSHN"
    prospector run --icp "KSA RE developers" --limit 30
    prospector leads --min-score 60
    prospector serve
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys

# Invocation name for hint/error strings: the installed console script is `prospector`
# (pyproject [project.scripts]); recommend that even when run as `python cli.py`.
PROG = "prospector"

from prospector import campaign, config, db, export as export_mod, icp as icp_mod
from prospector import notify as notify_mod, outreach, pipeline, reply as reply_mod, scrape, search


def _csv(value: str | None) -> list[str]:
    return [x.strip() for x in (value or "").split(",") if x.strip()]


def _conn():
    return db.init_db(config.DB_PATH)


def _resolve_icp(conn, name: str) -> tuple[dict, int]:
    rec = db.get_icp_by_name(conn, name)
    if not rec:
        sys.exit(f"ICP '{name}' not found. Create it with: {PROG} init-icp \"{name}\" ...")
    cfg = dict(rec["config"])
    cfg["name"] = rec["name"]
    return cfg, rec["id"]


# ---------------------------------------------------------------------------
def _probe_searxng(query: str = "test query proptech", limit: int = 3):
    """Probe SearXNG DIRECTLY (bypassing the merged search()).

    Returns (status, count): "OK" / "EMPTY" / "UNAVAILABLE" (backend missing) /
    "FAIL". The merged search() falls back to Google News RSS, so it can look
    healthy while SearXNG itself is down; this checks the real backend.
    """
    probe = getattr(search, "_searxng", None)
    if probe is None:
        return "UNAVAILABLE", 0
    try:
        res = probe(query, limit=limit, base_url=config.SEARXNG_URL) or []
        return ("OK" if res else "EMPTY"), len(res)
    except Exception as e:  # noqa: BLE001
        return f"FAIL ({type(e).__name__})", 0


def _probe_gnews(query: str = "test query proptech", limit: int = 3):
    """Probe the Google News RSS backbone DIRECTLY. Returns (status, count)."""
    probe = getattr(search, "_gnews", None)
    if probe is None:
        return "UNAVAILABLE", 0
    try:
        res = probe(query, limit) or []
        return ("OK" if res else "EMPTY"), len(res)
    except Exception as e:  # noqa: BLE001
        return f"FAIL ({type(e).__name__})", 0


def cmd_selfcheck(args):
    print("== Prospector selfcheck ==")
    print(json.dumps(config.summary(), indent=2))
    ok = True
    # Probe each search backend SEPARATELY so a SearXNG outage is not masked by
    # the Google News RSS fallback inside the merged search().
    sx_status, sx_n = _probe_searxng()
    gn_status, gn_n = _probe_gnews()
    print(f"[SearXNG] {sx_n} results", sx_status, "" if sx_status == "OK" else "(check :8888)")
    print(f"[Google News RSS] {gn_n} results", gn_status)
    # Discovery is healthy if at least one free backend returns results; flag a
    # SearXNG-only outage but do not fail the whole check when gnews carries it.
    search_ok = sx_status == "OK" or gn_status == "OK"
    if not search_ok:
        print("[search] DEGRADED: no free backend returned results")
    ok = ok and search_ok
    # DeepSeek
    if config.have_llm():
        try:
            from prospector import llm
            out = llm.complete("Reply with exactly: OK", max_tokens=5, temperature=0)
            print(f"[DeepSeek] -> {out!r}", "OK" if "OK" in out else "UNEXPECTED")
        except Exception as e:  # noqa: BLE001
            print(f"[DeepSeek] FAIL {type(e).__name__}: {e}")
            ok = False
    else:
        print("[DeepSeek] not configured")
        ok = False
    # DB probe: open the actual DB file (forces init_db's PRAGMA journal_mode,
    # which blows up on a corrupt/unwritable DB) so a broken local store is not
    # falsely reported READY.
    try:
        conn = db.init_db(config.DB_PATH)
        n_icps = len(db.list_icps(conn))
        conn.close()
        print(f"[DB] OK ({n_icps} ICPs)")
    except Exception as e:  # noqa: BLE001
        print(f"[DB] FAIL {type(e).__name__}: {e}")
        ok = False
    print("RESULT:", "READY" if ok else "DEGRADED")
    return 0 if ok else 1


def cmd_init_icp(args):
    conn = _conn()
    from prospector import presets
    # Start from a preset (if given), then let any explicit flag override it.
    base: dict = {}
    if getattr(args, "preset", "") :
        preset_cfg = presets.get_preset(args.preset, name=args.name)
        if not preset_cfg:
            sys.exit(f"Unknown preset '{args.preset}'. List them with: {PROG} presets")
        base = {k: v for k, v in preset_cfg.items() if k != "name"}
    explicit = {
        "titles": _csv(args.titles), "industries": _csv(args.industries),
        "geos": _csv(args.geos), "keywords": _csv(args.keywords),
        "exclude_keywords": _csv(args.exclude), "competitors": _csv(args.competitors),
        "sizes": _csv(args.sizes), "languages": _csv(args.languages),
        "seed_companies": _csv(args.seed),
    }
    merged = dict(base)
    for k, v in explicit.items():
        if v:                       # only override when the flag was provided
            merged[k] = v
    if not merged.get("languages"):
        merged["languages"] = ["en"]
    cfg = icp_mod.default_icp(args.name, **merged)
    icp_id = db.upsert_icp(conn, args.name, cfg)
    print(f"ICP '{args.name}' saved (id={icp_id}).")
    print(json.dumps(cfg, ensure_ascii=False, indent=2))


def cmd_presets(args):
    from prospector import presets
    print(f"Available ICP presets (use: {PROG} init-icp \"My name\" --preset <slug>):")
    for p in presets.list_presets():
        print(f"  {p['slug']:18} {p['name']}  ({', '.join(p['industries'])})")


def cmd_quickstart(args):
    """Zero-to-first-leads: selfcheck, ensure an ICP (preset if none), run, show leads."""
    import types as _types
    print("== Prospector quickstart ==\n[1/4] checking services...")
    cmd_selfcheck(_types.SimpleNamespace())
    conn = _conn()
    icps = db.list_icps(conn)
    if args.icp:
        name = args.icp
    elif icps:
        name = icps[0]["name"]
        print(f"\n[2/4] using existing ICP: {name}")
    else:
        from prospector import presets
        slug = args.preset or "ksa-real-estate"
        cfg = presets.get_preset(slug)
        if not cfg:
            sys.exit(f"Unknown preset '{slug}'. List them with: {PROG} presets")
        name = cfg["name"]
        db.upsert_icp(conn, name, cfg)
        print(f"\n[2/4] seeded ICP '{name}' from preset '{slug}'")
    cfg, icp_id = _resolve_icp(conn, name)
    print(f"[3/4] running the pipeline (limit={args.limit}); first run can take a minute...")
    stats = pipeline.run(
        conn, cfg, icp_id=icp_id, search_fn=search.search, fetch_fn=scrape.fetch_text,
        limit=args.limit, learnings=campaign.current_learnings(conn),
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print("\n[4/4] top leads:")
    cmd_leads(_types.SimpleNamespace(icp=name, status="", min_score=50,
                                     limit=10, verbose=True))
    print(f"\nDone. Open the dashboard with: {PROG} serve")


def cmd_list_icp(args):
    conn = _conn()
    for rec in db.list_icps(conn):
        c = rec["config"]
        print(f"[{rec['id']}] {rec['name']}  active={rec['active']}  "
              f"titles={len(c.get('titles',[]))} industries={c.get('industries')} geos={c.get('geos')}")


def cmd_detect(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    from prospector.signals import registry
    kinds = _csv(args.kinds) or None
    if kinds:
        # Validate against the registered detector names + kinds so a typo does
        # not silently return zero results.
        valid = set()
        for det in registry.ALL_DETECTORS:
            for v in (getattr(det, "name", None), getattr(det, "kind", None)):
                if v:
                    valid.add(v)
        unknown = [k for k in kinds if k not in valid]
        if unknown:
            sys.exit(f"Unknown --kinds value(s): {', '.join(unknown)}. "
                     f"Valid: {', '.join(sorted(valid))}.")
    stats = registry.run_all(conn, cfg, search_fn=search.search, fetch_fn=scrape.fetch_text,
                             limit=args.limit, kinds=kinds)
    print(json.dumps(stats, indent=2))


def cmd_deepen(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    from prospector.signals import deepen as deepen_mod
    stats = deepen_mod.deepen_signals(conn, cfg, fetch_fn=scrape.fetch_text,
                                      limit=args.limit)
    pipeline.rescore(conn, cfg, icp_id)
    print(json.dumps(stats, indent=2))


def cmd_resolve_social(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    from prospector.signals import social_resolve
    stats = social_resolve.resolve_social_companies(conn, cfg, limit=args.limit)
    pipeline.rescore(conn, cfg, icp_id)
    print(json.dumps(stats, indent=2))


def cmd_score(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    print(json.dumps(pipeline.rescore(conn, cfg, icp_id), indent=2))


def cmd_enrich(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    from prospector import enrich as enrich_mod
    stats = enrich_mod.run_enrichment(conn, cfg, search_fn=search.search,
                                      fetch_fn=scrape.fetch_text, limit=args.limit)
    pipeline.rescore(conn, cfg, icp_id)
    print(json.dumps(stats, indent=2))


def cmd_find_people(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    from prospector import people
    stats = people.find_people(
        conn, cfg, icp_id, search_fn=search.search, fetch_fn=scrape.fetch_text,
        limit=args.limit, resolve_websites=not args.no_website,
    )
    print(json.dumps(stats, indent=2))


def cmd_re_enrich(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    from prospector import enrich as enrich_mod, people
    stats = enrich_mod.re_enrich_contacts(
        conn, search_fn=search.search, fetch_fn=scrape.fetch_text,
        resolve_website_fn=lambda n: people.resolve_company_website(
            n, search_fn=search.search, fetch_fn=scrape.fetch_text),
        limit=args.limit,
    )
    pipeline.rescore(conn, cfg, icp_id)
    print(json.dumps(stats, indent=2))


def cmd_onboard(args):
    """Draft an ICP from a website URL or a free-text description (the signature
    hook). Prints the drafted config; --save upserts it."""
    from prospector import onboard as onboard_mod
    target = (args.target or "").strip()
    is_url = target.lower().startswith(("http://", "https://")) or "." in target.split()[0]
    draft = (onboard_mod.draft_icp_from_url(target) if is_url
             else onboard_mod.draft_icp_from_text(target))
    if draft.get("error"):
        sys.exit(f"Could not build an ICP from that: {draft['error']}.")
    cfg = draft["config"]
    print(json.dumps({"name": draft["name"], "config": cfg}, ensure_ascii=False, indent=2))
    if args.save:
        conn = _conn()
        icp_id = db.upsert_icp(conn, draft["name"], cfg)
        print(f"Saved ICP '{draft['name']}' (id={icp_id}). Run it with: {PROG} run --icp \"{draft['name']}\"")


def cmd_import(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    from prospector import import_leads
    try:
        with open(args.file, "rb") as fh:
            rows = import_leads.parse_rows(fh.read(), args.file)
    except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
        sys.exit(f"Cannot read {args.file}: {e}")
    if not rows:
        print("No rows found (expected a CSV/XLSX with a company column).")
        return
    stats = import_leads.import_rows(conn, rows, icp_cfg=cfg, icp_id=icp_id)
    if not args.no_enrich:
        from prospector import enrich as enrich_mod
        enrich_mod.run_enrichment(conn, cfg, search_fn=search.search,
                                  fetch_fn=scrape.fetch_text, limit=max(stats["leads"], 20))
        pipeline.rescore(conn, cfg, icp_id)
    print(json.dumps(stats, indent=2))


def cmd_draft(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    leads = db.list_leads(conn, icp_id=icp_id, min_score=args.min_score, limit=args.limit)
    learn = campaign.current_learnings(conn)
    n = 0
    for lead in leads:
        if lead["status"] in ("disqualified", "contacted", "replied", "booked"):
            continue
        if db.list_messages(conn, lead_id=lead["id"], limit=1):
            continue
        try:
            mid = outreach.draft_for_lead(conn, lead["id"], channel=args.channel, learnings=learn)
            n += 1
            print(f"  drafted #{mid} for {lead['company_name']} ({lead['score']})")
        except Exception as e:  # noqa: BLE001
            print(f"  [skip] lead {lead['id']}: {type(e).__name__}")
    print(f"Drafted {n} messages.")


def cmd_run(args):
    conn = _conn()
    cfg, icp_id = _resolve_icp(conn, args.icp)
    learn = campaign.current_learnings(conn)
    stats = pipeline.run(
        conn, cfg, icp_id=icp_id, search_fn=search.search, fetch_fn=scrape.fetch_text,
        limit=args.limit, do_enrich=not args.no_enrich, draft=not args.no_draft,
        channel=args.channel, learnings=learn,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if args.notify:
        n, ok = notify_mod.notify_hot_leads(conn, min_score=args.min_score)
        if ok:
            print(f"Notified {n} hot leads to Telegram.")
        else:
            print(f"Formatted {n} hot leads but Telegram delivery FAILED "
                  "(check TELEGRAM_TOKEN / TELEGRAM_USER_ID).")


def cmd_leads(args):
    conn = _conn()
    icp_id = None
    if args.icp:
        _, icp_id = _resolve_icp(conn, args.icp)
    leads = db.list_leads(conn, status=args.status, icp_id=icp_id,
                          min_score=args.min_score, limit=args.limit)
    if not leads:
        print("No leads.")
        return
    for l in leads:
        contact = f"{l.get('contact_name') or 'n/a'} ({l.get('contact_title') or 'n/a'})"
        print(f"[{l['score']:5.1f}] {l['company_name'][:32]:32}  {l.get('signal_kind') or 'n/a':20}  "
              f"{contact[:40]:40}  {l['status']}")
        if args.verbose and l.get("reason"):
            print(f"          why: {l['reason']}")


def cmd_messages(args):
    conn = _conn()
    msgs = db.list_messages(conn, lead_id=args.lead, status=args.status, limit=args.limit)
    for m in msgs:
        print(f"--- msg #{m['id']} lead={m['lead_id']} {m['channel']}/{m['status']} ({m['language']}) ---")
        if m.get("subject"):
            print(f"Subject: {m['subject']}")
        print(m.get("body") or "")
        print()


def cmd_replies(args):
    conn = _conn()
    if args.action == "ingest":
        rid = reply_mod.ingest_reply(conn, lead_id=args.lead, message_id=args.message, text=args.text)
        rec = [r for r in db.list_replies(conn) if r["id"] == rid]
        print(f"Reply #{rid} ingested.")
        if rec:
            print("Sentiment:", rec[0]["sentiment"])
            print("Draft reply:\n", rec[0]["draft_reply"])
    else:
        for r in db.list_replies(conn, draft_status=args.status, limit=args.limit):
            print(f"--- reply #{r['id']} lead={r['lead_id']} sentiment={r['sentiment']} "
                  f"status={r['draft_status']} ---")
            print("IN :", (r.get("text") or "")[:200])
            print("OUT:", (r.get("draft_reply") or "")[:400])
            print()


def cmd_followups(args):
    from prospector import sequences
    conn = _conn()
    out = sequences.run_followups(conn, learnings=campaign.current_learnings(conn))
    print(json.dumps(out, indent=2))


def cmd_optimize(args):
    conn = _conn()
    print(json.dumps(campaign.optimize(conn), indent=2, ensure_ascii=False))


def cmd_report(args):
    conn = _conn()
    print(json.dumps(campaign.weekly_report(conn), indent=2, ensure_ascii=False))


def cmd_export(args):
    conn = _conn()
    if args.xlsx:
        path = export_mod.export_xlsx(conn, args.xlsx, min_score=args.min_score)
        print(f"Wrote {path}")
    if args.csv:
        n = export_mod.export_csv(conn, args.csv, min_score=args.min_score)
        print(f"Wrote {n} rows to {args.csv}")
    if args.crm:
        print(json.dumps(export_mod.sync_leads(conn, target=args.crm, min_score=args.min_score), indent=2))


def cmd_notify(args):
    conn = _conn()
    n, ok = notify_mod.notify_hot_leads(conn, min_score=args.min_score, limit=args.limit)
    if ok:
        print(f"Notified {n} hot leads.")
        return 0
    print(f"Formatted {n} hot leads but Telegram delivery FAILED "
          "(check TELEGRAM_TOKEN / TELEGRAM_USER_ID).")
    return 1


def cmd_mcp(args):
    """Run the MCP server (stdio) so Claude can drive Prospector in natural language."""
    from prospector.mcp_server import main as mcp_main
    mcp_main()


def cmd_serve(args):
    from prospector.web.app import create_app
    # reap=True: reset jobs left stuck on running/queued by a previous crash/restart.
    app = create_app(reap=True)
    if args.debug:
        # Werkzeug dev server: reloader + debugger, local use only.
        app.run(host=args.host, port=args.port, debug=True)
        return
    # Production: a real WSGI server (request timeouts, multi-threaded, no
    # "development server" warning). waitress is pure-Python (no build deps).
    from waitress import serve
    print(f"Prospector serving on http://{args.host}:{args.port} (waitress, {args.threads} threads)")
    serve(app, host=args.host, port=args.port, threads=args.threads,
          channel_timeout=120, ident="prospector")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="prospector", description="Free-first signal-based prospecting engine")
    p.add_argument("--db", default=None,
                   help="override the sqlite DB path (default: PROSPECTOR_DB_PATH/PROSPECTOR_DB or data/prospector.db)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selfcheck", help="check config + search + LLM + DB are healthy"
                   ).set_defaults(func=cmd_selfcheck)

    s = sub.add_parser("onboard",
                       help="draft an ICP from a website URL or a description (the signature hook)")
    s.set_defaults(func=cmd_onboard)
    s.add_argument("target", help="a website URL or a sentence describing what you sell")
    s.add_argument("--save", action="store_true", help="upsert the drafted ICP")

    s = sub.add_parser("init-icp", help="create/update an ICP (optionally from a preset)")
    s.set_defaults(func=cmd_init_icp)
    s.add_argument("name", help="ICP name, e.g. \"KSA real estate developers\"")
    s.add_argument("--preset", default="",
                   help=f"start from a preset (see: {PROG} presets); flags override it")
    _ICP_FLAG_HELP = {
        "titles": "buyer job titles, comma-separated (CEO, Managing Director)",
        "industries": "target industries (real estate, proptech)",
        "geos": "geographies (Saudi Arabia, Riyadh, GCC)",
        "keywords": "positive relevance terms (off-plan, residential)",
        "exclude": "disqualifier keywords (student, internship)",
        "competitors": "named competitors for the competitor-engagement detector",
        "sizes": "company size bands (51-200, 201-500)",
        "languages": "outreach languages as ISO codes (en, ar, fr)",
        "seed": "known target accounts to seed discovery",
    }
    for f in ("titles", "industries", "geos", "keywords", "exclude", "competitors",
              "sizes", "languages", "seed"):
        s.add_argument(f"--{f}", default="", help=_ICP_FLAG_HELP[f])

    sub.add_parser("list-icp", help="list saved ICPs").set_defaults(func=cmd_list_icp)
    sub.add_parser("presets", help="list ready-made ICP presets").set_defaults(func=cmd_presets)
    sub.add_parser("mcp", help="run the MCP server (drive Prospector from Claude)").set_defaults(func=cmd_mcp)

    s = sub.add_parser("quickstart",
                       help="zero-to-first-leads: selfcheck, seed an ICP, run, show leads")
    s.set_defaults(func=cmd_quickstart)
    s.add_argument("--icp", default="", help="use this existing ICP instead of a preset")
    s.add_argument("--preset", default="", help="preset slug to seed when no ICP exists")
    s.add_argument("--limit", type=int, default=15)

    s = sub.add_parser("detect", help="run signal detectors for an ICP"); s.set_defaults(func=cmd_detect)
    s.add_argument("--icp", required=True); s.add_argument("--limit", type=int, default=20)
    s.add_argument("--kinds", default="")

    s = sub.add_parser("deepen", help="deep-extract the top-N high-value signals "
                       "(full article body -> richer grounded summary)")
    s.set_defaults(func=cmd_deepen)
    s.add_argument("--icp", required=True)
    s.add_argument("--limit", type=int, default=5)

    s = sub.add_parser("resolve-social", help="resolve company-less social signals "
                       "to an actor company (unlocks competitor/post engagement leads)")
    s.set_defaults(func=cmd_resolve_social)
    s.add_argument("--icp", required=True)
    s.add_argument("--limit", type=int, default=20)

    s = sub.add_parser("score", help="re-score all leads for an ICP"); s.set_defaults(func=cmd_score)
    s.add_argument("--icp", required=True)

    s = sub.add_parser("enrich", help="find decision-makers + emails for an ICP's companies"); s.set_defaults(func=cmd_enrich)
    s.add_argument("--icp", required=True); s.add_argument("--limit", type=int, default=15)

    s = sub.add_parser("find-people", help="people-first: target a profile -> find "
                       "matching people on LinkedIn -> resolve company + email -> leads")
    s.set_defaults(func=cmd_find_people)
    s.add_argument("--icp", required=True); s.add_argument("--limit", type=int, default=10)
    s.add_argument("--no-website", action="store_true",
                   help="skip company website resolution (no email guessing)")

    s = sub.add_parser("re-enrich", help="retry email resolution for contacts that "
                       "have no email yet (e.g. people-first leads found while throttled)")
    s.set_defaults(func=cmd_re_enrich)
    s.add_argument("--icp", required=True); s.add_argument("--limit", type=int, default=50)

    s = sub.add_parser("import", help="bulk-import a CSV/XLSX company list and enrich it")
    s.set_defaults(func=cmd_import)
    s.add_argument("file"); s.add_argument("--icp", required=True)
    s.add_argument("--no-enrich", action="store_true",
                   help="just import + score, skip contact enrichment")

    s = sub.add_parser("draft", help="draft outreach for the top undrafted leads"); s.set_defaults(func=cmd_draft)
    s.add_argument("--icp", required=True); s.add_argument("--limit", type=int, default=20)
    s.add_argument("--min-score", type=float, default=60); s.add_argument("--channel", default="email")

    s = sub.add_parser("run", help="full pipeline: detect -> score -> enrich -> draft"); s.set_defaults(func=cmd_run)
    s.add_argument("--icp", required=True); s.add_argument("--limit", type=int, default=20)
    s.add_argument("--no-enrich", action="store_true"); s.add_argument("--no-draft", action="store_true")
    s.add_argument("--channel", default="email"); s.add_argument("--notify", action="store_true")
    s.add_argument("--min-score", type=float, default=60)

    s = sub.add_parser("leads", help="list scored leads"); s.set_defaults(func=cmd_leads)
    s.add_argument("--icp", default=""); s.add_argument("--status", default="")
    s.add_argument("--min-score", type=float, default=0); s.add_argument("--limit", type=int, default=50)
    s.add_argument("--verbose", "-v", action="store_true")

    s = sub.add_parser("messages", help="show drafted/sent messages"); s.set_defaults(func=cmd_messages)
    s.add_argument("--lead", type=int); s.add_argument("--status", default=""); s.add_argument("--limit", type=int, default=50)

    s = sub.add_parser("replies", help="ingest or list inbound replies"); s.set_defaults(func=cmd_replies)
    s.add_argument("action", choices=["ingest", "list"])
    s.add_argument("--lead", type=int); s.add_argument("--message", type=int)
    s.add_argument("--text", default=""); s.add_argument("--status", default=""); s.add_argument("--limit", type=int, default=50)

    sub.add_parser("followups",
                   help="draft the next cadence step for contacted, unanswered leads"
                   ).set_defaults(func=cmd_followups)
    sub.add_parser("optimize", help="recompute the winning outreach pattern from outcomes").set_defaults(func=cmd_optimize)
    sub.add_parser("report", help="print a performance + pipeline snapshot").set_defaults(func=cmd_report)

    s = sub.add_parser("export", help="export leads to CSV/XLSX or push to a CRM"); s.set_defaults(func=cmd_export)
    s.add_argument("--csv", default=""); s.add_argument("--xlsx", default="")
    s.add_argument("--crm", default=""); s.add_argument("--min-score", type=float, default=0)

    s = sub.add_parser("notify", help="push a Telegram digest of hot leads")
    s.set_defaults(func=cmd_notify)
    s.add_argument("--min-score", type=float, default=60); s.add_argument("--limit", type=int, default=10)

    s = sub.add_parser("serve", help="run the web dashboard (waitress)"); s.set_defaults(func=cmd_serve)
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=config.WEB_PORT)
    s.add_argument("--debug", action="store_true")
    s.add_argument("--threads", type=int, default=8, help="waitress worker threads (prod)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, "db", None):
        config.DB_PATH = args.db          # global --db override (operational safety)
    try:
        rc = args.func(args)
    except (sqlite3.Error, OSError) as e:
        # A corrupt/locked DB or IO error gets a clean one-liner, not a raw
        # traceback (matches the existing sys.exit() convention).
        sys.exit(f"{PROG}: {type(e).__name__}: {e}")
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
