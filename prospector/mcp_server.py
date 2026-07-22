"""MCP server: drive Prospector from Claude in natural language.

A natural-language surface is a standout differentiator, and a natural fit for a
Claude-driven workflow. Exposes find / score / enrich / write / analytics as MCP tools over
stdio (run: ``prospector mcp``). Each MCP tool is a thin wrapper over a plain
``tool_*`` function so the logic is unit-tested without the transport.

Draft-first: tools draft outreach, they never send. The do-not-contact gate is
honored. Each tool opens its own short-lived SQLite connection.
"""

from __future__ import annotations

import logging

from . import config, db

log = logging.getLogger("prospector.mcp")


def _conn():
    return db.init_db(config.DB_PATH)


# ---------------------------------------------------------------------------
# Tool logic (plain, testable functions)
# ---------------------------------------------------------------------------
def tool_list_icps() -> list[dict]:
    """List configured Ideal Customer Profiles."""
    conn = _conn()
    try:
        return [{"id": r["id"], "name": r["name"], "active": bool(r["active"]),
                 "industries": r["config"].get("industries", []),
                 "geos": r["config"].get("geos", [])}
                for r in db.list_icps(conn)]
    finally:
        conn.close()


def tool_find_leads(*, icp_name: str | None = None, min_score: float = 0,
                    status: str | None = None, limit: int = 20) -> list[dict]:
    """Find the highest-intent leads (who is in buying mode now)."""
    conn = _conn()
    try:
        icp_id = None
        if icp_name:
            rec = db.get_icp_by_name(conn, icp_name)
            if not rec:
                return [{"error": f"ICP '{icp_name}' not found"}]
            icp_id = rec["id"]
        rows = db.list_leads(conn, icp_id=icp_id, min_score=min_score,
                             status=status or None, limit=max(1, min(limit, 100)))
        return [{"id": l["id"], "company": l["company_name"], "score": l["score"],
                 "signal": l.get("signal_kind"), "contact": l.get("contact_name"),
                 "title": l.get("contact_title"), "email": l.get("contact_email"),
                 "status": l["status"], "why": l.get("reason")} for l in rows]
    finally:
        conn.close()


def tool_lead_detail(lead_id: int) -> dict:
    """Full detail for one lead: company, contact, signals, scoring rationale."""
    from . import enrich
    conn = _conn()
    try:
        row = db.get_lead_full(conn, lead_id)   # point lookup, not a capped scan
        if not row:
            return {"error": f"lead {lead_id} not found"}
        signals = db.get_signals(conn, company_id=row["company_id"], limit=20)
        contacts = db.get_contacts(conn, row["company_id"])
        c = contacts[0] if contacts else {}
        return {
            "id": lead_id, "company": row["company_name"], "score": row["score"],
            "status": row["status"], "why": row.get("reason"),
            "industry": row.get("industry"), "website": row.get("website"),
            "contact": {"name": c.get("name"), "title": c.get("title"),
                        "email": c.get("email"),
                        # Honest label: a waterfall email is a guess; only the
                        # domain MX was checked, never the mailbox. Mirrors the
                        # web + CSV surfaces (PF.4) so the LLM never sees 'verified'.
                        "email_status": enrich.email_status_label(c.get("email_status"))
                        if c else None},
            "signals": [{"kind": s["kind"], "title": s.get("title"),
                         "date": s.get("signal_date"), "url": s.get("url")}
                        for s in signals],
        }
    finally:
        conn.close()


def tool_query_analytics() -> dict:
    """Pipeline analytics: counts, signal mix, reply rate, top leads."""
    from . import campaign
    conn = _conn()
    try:
        return campaign.weekly_report(conn)
    finally:
        conn.close()


def tool_draft_outreach(lead_id: int, channel: str = "email") -> dict:
    """Draft (never send) a signal-aware outreach message for a lead."""
    from . import campaign, outreach
    conn = _conn()
    try:
        mid = outreach.draft_for_lead(conn, lead_id, channel=channel,
                                      learnings=campaign.current_learnings(conn),
                                      timeout=45)
        msg = db.get_message(conn, mid)
        return {"message_id": mid, "channel": msg["channel"],
                "subject": msg.get("subject"), "body": msg.get("body"),
                "status": msg["status"]}
    except outreach.SuppressedError:
        return {"error": "this contact is on the do-not-contact list"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        conn.close()


def tool_create_icp(name: str, *, titles=None, industries=None, geos=None,
                    keywords=None, exclude_keywords=None, competitors=None,
                    sizes=None, languages=None, seed_companies=None) -> dict:
    """Create or update an Ideal Customer Profile."""
    from . import icp as icp_mod

    def _lst(v):
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return list(v) if v else []

    conn = _conn()
    try:
        cfg = icp_mod.default_icp(
            name, titles=_lst(titles), industries=_lst(industries),
            geos=_lst(geos), keywords=_lst(keywords),
            exclude_keywords=_lst(exclude_keywords), competitors=_lst(competitors),
            sizes=_lst(sizes), languages=_lst(languages) or ["en"],
            seed_companies=_lst(seed_companies))
        icp_id = db.upsert_icp(conn, name, cfg)
        return {"id": icp_id, "name": name, "config": cfg}
    finally:
        conn.close()


def tool_onboard_from_url(url: str) -> dict:
    """Draft an ICP from a company website (free scrape + LLM). Review then save."""
    from . import onboard
    draft = onboard.draft_icp_from_url(url)
    if draft.get("error"):
        return {"error": draft["error"]}
    return {"name": draft["name"], "config": draft["config"],
            "source_url": draft.get("source_url")}


def tool_run_pipeline(icp_name: str, limit: int = 20) -> dict:
    """Run detect -> score -> enrich -> draft for an ICP. Returns run stats."""
    from . import campaign, pipeline, scrape, search
    conn = _conn()
    try:
        rec = db.get_icp_by_name(conn, icp_name)
        if not rec:
            return {"error": f"ICP '{icp_name}' not found"}
        cfg = dict(rec["config"])
        cfg["name"] = rec["name"]
        return pipeline.run(conn, cfg, icp_id=rec["id"], search_fn=search.search,
                            fetch_fn=scrape.fetch_text, limit=max(1, min(limit, 50)),
                            learnings=campaign.current_learnings(conn))
    finally:
        conn.close()


def tool_find_people(icp_name: str, limit: int = 10) -> dict:
    """People-first: find PEOPLE matching an ICP profile on LinkedIn, resolve
    their company + email, and create scored leads. Returns run stats."""
    from . import people, scrape, search
    conn = _conn()
    try:
        rec = db.get_icp_by_name(conn, icp_name)
        if not rec:
            return {"error": f"ICP '{icp_name}' not found"}
        cfg = dict(rec["config"])
        cfg["name"] = rec["name"]
        return people.find_people(conn, cfg, rec["id"], search_fn=search.search,
                                  fetch_fn=scrape.fetch_text,
                                  limit=max(1, min(limit, 25)))
    finally:
        conn.close()


def tool_suppress(lead_id: int) -> dict:
    """Add a lead's contact to the do-not-contact list and disqualify it."""
    conn = _conn()
    try:
        ok = db.suppress_lead(conn, lead_id, reason="mcp")
        db.update_lead_status(conn, lead_id, "disqualified", reason="do-not-contact")
        return {"suppressed": ok, "lead_id": lead_id}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# MCP transport (thin FastMCP wrappers)
# ---------------------------------------------------------------------------
def build_server():
    """Build the FastMCP server exposing the tools above."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("prospector")

    @server.tool()
    def list_icps() -> list:
        """List configured Ideal Customer Profiles."""
        return tool_list_icps()

    @server.tool()
    def find_leads(icp_name: str = "", min_score: float = 0,
                   status: str = "", limit: int = 20) -> list:
        """Find the highest-intent leads (who is in buying mode now)."""
        return tool_find_leads(icp_name=icp_name or None, min_score=min_score,
                               status=status or None, limit=limit)

    @server.tool()
    def lead_detail(lead_id: int) -> dict:
        """Full detail for one lead (company, contact, signals, why)."""
        return tool_lead_detail(lead_id)

    @server.tool()
    def query_analytics() -> dict:
        """Pipeline analytics: counts, signal mix, reply rate, top leads."""
        return tool_query_analytics()

    @server.tool()
    def draft_outreach(lead_id: int, channel: str = "email") -> dict:
        """Draft (never send) a signal-aware outreach message for a lead."""
        return tool_draft_outreach(lead_id, channel=channel)

    @server.tool()
    def create_icp(name: str, titles: str = "", industries: str = "",
                   geos: str = "", keywords: str = "", exclude_keywords: str = "",
                   competitors: str = "", sizes: str = "", languages: str = "",
                   seed_companies: str = "") -> dict:
        """Create/update an ICP (comma-separated fields). Full parity with the
        CLI/web: exclude_keywords drive disqualifiers, languages select draft
        language, sizes gate company-size fit, seed_companies seed discovery."""
        return tool_create_icp(name, titles=titles, industries=industries,
                               geos=geos, keywords=keywords,
                               exclude_keywords=exclude_keywords,
                               competitors=competitors, sizes=sizes,
                               languages=languages, seed_companies=seed_companies)

    @server.tool()
    def onboard_from_url(url: str) -> dict:
        """Draft an ICP from a company website (review, then create_icp)."""
        return tool_onboard_from_url(url)

    @server.tool()
    def run_pipeline(icp_name: str, limit: int = 20) -> dict:
        """Run detect->score->enrich->draft for an ICP. Returns stats."""
        return tool_run_pipeline(icp_name, limit=limit)

    @server.tool()
    def find_people(icp_name: str, limit: int = 10) -> dict:
        """Find PEOPLE matching an ICP profile on LinkedIn (people-first):
        resolve their company + email and create scored leads. Returns stats."""
        return tool_find_people(icp_name, limit=limit)

    @server.tool()
    def suppress(lead_id: int) -> dict:
        """Add a lead's contact to do-not-contact and disqualify it."""
        return tool_suppress(lead_id)

    return server


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
