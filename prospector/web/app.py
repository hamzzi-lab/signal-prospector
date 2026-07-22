"""Flask dashboard for Prospector.

Read views: dashboard, leads (sorted by score), lead detail (signals + drafts),
signals feed, reply inbox. Actions: generate/approve/mark-sent a draft, approve a
reply draft, advance a lead's status. Heavy runs (detect/enrich) stay in the CLI.
"""

from __future__ import annotations

import hmac
import html
import re
import sqlite3
from urllib.parse import urlparse

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def _extract_email(value) -> str:
    """Pull a bare email out of a 'Name <email>' / raw string. '' if none."""
    m = _EMAIL_RE.search(str(value or ""))
    return m.group(0).lower() if m else ""

from flask import (Flask, Response, flash, g, redirect, render_template, request,
                   url_for)

from .. import (campaign, config, db, email_send, export as export_mod, health,
                icp as icp_mod, import_leads as import_mod, jobs,
                onboard as onboard_mod, outreach, pipeline, reply as reply_mod)


def _conn():
    if "conn" not in g:
        g.conn = db.init_db(config.DB_PATH)
    return g.conn


# The nine list attributes of an ICP config (the comma-separated form fields).
_ICP_LIST_FIELDS = ("titles", "industries", "geos", "keywords", "exclude_keywords",
                    "competitors", "sizes", "languages", "seed_companies")


def _csv(value) -> list[str]:
    """Split a comma field into a clean list (mirrors cli.py's _csv)."""
    return [x.strip() for x in (value or "").split(",") if x.strip()]


def _page_arg() -> int:
    """Parse ?page= into a 1-based page number (junk -> 1)."""
    try:
        return max(1, int(request.args.get("page", 1) or 1))
    except (TypeError, ValueError):
        return 1


def _icp_cfg_from_form(form, name: str) -> dict:
    """Build an ICP config dict from the create/edit form's comma fields."""
    over = {f: _csv(form.get(f)) for f in _ICP_LIST_FIELDS}
    if not over["languages"]:
        over["languages"] = ["en"]
    return icp_mod.default_icp(name, **over)


_SAFE_URL_SCHEMES = ("http://", "https://", "mailto:")
# Allowed lead/message status + action values (defense against tampered POSTs).
_LEAD_STATUSES = frozenset(
    ("new", "qualified", "contacted", "replied", "booked", "disqualified")
)
_MESSAGE_ACTIONS = frozenset(("approve", "sent", "skip"))


def safe_url(value) -> str:
    """Return ``value`` only if it is a safe external href, else '#'.

    Scraped / LLM-sourced URLs (signal.url, company.website, contact.linkedin_url,
    message source) are rendered as live anchors. A 'javascript:' or 'data:' URI
    would execute on click (stored XSS). Allow only http(s) and mailto; anything
    else (including blank, javascript:, data:, vbscript:) collapses to '#'.
    """
    if not value:
        return "#"
    candidate = str(value).strip()
    if candidate.lower().startswith(_SAFE_URL_SCHEMES):
        return candidate
    return "#"


class _PrefixMiddleware:
    """Honor a reverse-proxy mount point (e.g. /prospector) so url_for resolves."""

    def __init__(self, app, prefix: str):
        self.app = app
        self.prefix = prefix.rstrip("/")

    def __call__(self, environ, start_response):
        if not self.prefix:
            return self.app(environ, start_response)
        path = environ.get("PATH_INFO", "")
        # Only claim the mount point when PATH_INFO is the prefix itself or a
        # path under it (boundary = end-of-string or a following '/'). A request
        # that does not start with the prefix is passed through untouched, so a
        # bare '/healthz' is not silently rewritten to a 404.
        if path == self.prefix or path.startswith(self.prefix + "/"):
            environ["SCRIPT_NAME"] = self.prefix
            environ["PATH_INFO"] = path[len(self.prefix):]
        return self.app(environ, start_response)


def create_app(reap: bool = False) -> Flask:
    app = Flask(__name__)
    # Session/flash secret (stable across restarts; see config._secret_key).
    app.secret_key = config.SECRET_KEY

    # Serve-startup reaper: a background job thread dies with the process on a
    # restart, leaving its row stuck on running/queued (blocks the anti-stampede
    # guard + an infinite dashboard poll). Reset stale rows once at boot.
    if reap:
        try:
            c = db.init_db(config.DB_PATH)
            n = db.reap_stale_jobs(c)
            c.close()
            if n:
                app.logger.info("reaped %d stale job(s) at startup", n)
        except Exception as e:  # noqa: BLE001 - reaping must not block startup
            app.logger.warning("job reap at startup failed: %s", e)

    prefix = config._get("PROSPECTOR_URL_PREFIX") if hasattr(config, "_get") else ""
    if prefix:
        app.wsgi_app = _PrefixMiddleware(app.wsgi_app, prefix)

    @app.before_request
    def _csrf_guard():
        """Lightweight CSRF defense: reject a state-changing request whose Origin
        or Referer is a different host. Same-origin browser POSTs send a matching
        Origin/Referer; tools with neither (curl, server-to-server) are allowed.
        """
        if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
            return None
        src = request.headers.get("Origin") or request.headers.get("Referer")
        if not src:
            return None
        src_host = urlparse(src).netloc
        if not src_host:
            return None
        allowed = {request.host}
        extra = config._get("PROSPECTOR_ALLOWED_HOSTS") if hasattr(config, "_get") else ""
        if extra:
            allowed.update(h.strip() for h in extra.split(",") if h.strip())
        if src_host not in allowed:
            return "cross-origin request blocked", 403
        return None

    @app.teardown_appcontext
    def _close(_exc):
        c = g.pop("conn", None)
        if c is not None:
            c.close()

    @app.template_filter("nl2br")
    def nl2br(s):
        return html.escape(s or "").replace("\n", "<br>")

    @app.template_filter("safe_url")
    def _safe_url_filter(value):
        return safe_url(value)

    @app.template_filter("nodash")
    def _nodash(value):
        """Strip em/en-dashes from client-facing free text (permanent no-dash
        rule). Reuses the outreach sanitizer; applied to scraped reason/signal
        prose the dashboard renders."""
        return outreach.strip_dashes(value or "")

    @app.template_filter("email_label")
    def _email_label(status):
        """Honest email_status label (a waterfall email is a guess, never 'verified')."""
        from .. import enrich
        return enrich.email_status_label(status)

    # -- read views --------------------------------------------------------
    @app.route("/")
    def index():
        conn = _conn()
        return render_template(
            "index.html", stats=db.stats(conn),
            report=campaign.weekly_report(conn), funnel=db.lead_funnel(conn),
            icps=db.list_icps(conn), cfg=config.summary(),
            last_job=db.latest_job(conn), health=health.config_status(),
        )

    @app.route("/leads")
    def leads():
        conn = _conn()
        status = request.args.get("status") or None
        # Defensive parse: a junk min_score (e.g. ?min_score=abc) must not 500.
        try:
            min_score = float(request.args.get("min_score", 0) or 0)
        except (TypeError, ValueError):
            min_score = 0.0
        q = (request.args.get("q") or "").strip()
        sort = request.args.get("sort") or "score"
        if sort not in db._LEAD_SORTS:
            sort = "score"
        page, page_size = _page_arg(), 50
        total = db.count_leads(conn, status=status, min_score=min_score, q=q)
        rows = db.list_leads(conn, status=status, min_score=min_score, q=q, sort=sort,
                             limit=page_size, offset=(page - 1) * page_size)
        crm = {"hubspot": export_mod._crm_configured("hubspot"),
               "pipedrive": export_mod._crm_configured("pipedrive")}
        return render_template("leads.html", leads=rows, status=status,
                               min_score=min_score, q=q, sort=sort, crm=crm, page=page,
                               page_size=page_size, total=total,
                               pages=max(1, -(-total // page_size)),
                               icps=db.list_icps(conn))

    @app.route("/companies")
    def companies():
        """Searchable directory of your own companies + contacts (faceted)."""
        conn = _conn()
        q = (request.args.get("q") or "").strip()
        industry = (request.args.get("industry") or "").strip() or None
        geo = (request.args.get("geo") or "").strip() or None
        he = request.args.get("has_email")
        has_email = True if he in ("1", "true", "on") else (False if he == "0" else None)
        results = db.search_companies(conn, q, industry=industry, geo=geo,
                                      has_email=has_email, limit=200)
        return render_template("companies.html", results=results, q=q,
                               industry=industry or "", geo=geo or "",
                               has_email=he or "")

    @app.route("/lead/<int:lead_id>")
    def lead(lead_id):
        conn = _conn()
        # Point lookup, not a linear scan of a capped list_leads (which would
        # 404 any lead past the cap once the dataset grows).
        row = db.get_lead_full(conn, lead_id)
        if not row:
            return "Lead not found", 404
        signals = db.get_signals(conn, company_id=row["company_id"], limit=50)
        messages = db.list_messages(conn, lead_id=lead_id, limit=50)
        contacts = db.get_contacts(conn, row["company_id"])
        return render_template("lead.html", lead=row, signals=signals,
                               messages=messages, contacts=contacts)

    @app.route("/signals")
    def signals():
        conn = _conn()
        kind = request.args.get("kind") or None
        page, page_size = _page_arg(), 50
        total = db.count_signals(conn, kind=kind)
        rows = db.get_signals(conn, kind=kind, limit=page_size,
                              offset=(page - 1) * page_size)
        # attach company name
        for r in rows:
            comp = db.get_company(conn, r["company_id"]) if r["company_id"] else None
            r["company_name"] = comp["name"] if comp else "n/a"
        return render_template("signals.html", signals=rows, kind=kind, page=page,
                               page_size=page_size, total=total,
                               pages=max(1, -(-total // page_size)))

    @app.route("/replies")
    def replies():
        conn = _conn()
        rows = db.list_replies(conn, limit=200)
        return render_template("replies.html", replies=rows,
                               leads=db.list_leads(conn, limit=500))

    @app.route("/replies/ingest", methods=["POST"])
    def replies_ingest():
        """Paste a prospect's reply -> classify sentiment + draft a response.

        This is the primary path for replies to enter the system until an email
        integration exists; it makes the reply-management half self-serve.
        """
        conn = _conn()
        text = (request.form.get("text") or "").strip()
        if not text:
            flash("Paste the prospect's reply first.", "error")
            return redirect(url_for("replies"))
        lead_id = request.form.get("lead_id", type=int)
        try:
            rid = reply_mod.ingest_reply(conn, lead_id=lead_id, text=text)
            rec = next((r for r in db.list_replies(conn) if r["id"] == rid), None)
            sentiment = rec["sentiment"] if rec else "n/a"
            flash(f"Reply ingested (sentiment: {sentiment}). A draft is ready below.",
                  "success")
        except Exception as e:  # noqa: BLE001 - surface, never silently swallow
            app.logger.warning("reply ingest failed: %s", e)
            flash(f"Could not ingest the reply: {type(e).__name__}.", "error")
        return redirect(url_for("replies"))

    @app.route("/webhook/reply", methods=["POST"])
    def webhook_reply():
        """Token-guarded inbound reply ingestion for an email provider / integration.

        DISABLED unless config.WEBHOOK_TOKEN is set; then a matching token
        (?token= or X-Webhook-Token header) is required. Accepts JSON or form:
        {text|body, from|email, message_id?}. Threads the reply to a lead by an
        explicit message_id, else by the sender's email, then classifies + drafts
        it (orphan but stored when no lead matches). Closes the reply loop without
        a human pasting the message.
        """
        token_cfg = (config.WEBHOOK_TOKEN or "").strip()
        if not token_cfg:
            return {"error": "webhook not configured"}, 503
        supplied = (request.args.get("token")
                    or request.headers.get("X-Webhook-Token") or "").strip()
        # Constant-time compare so the token can't be recovered by timing.
        if not supplied or not hmac.compare_digest(supplied, token_cfg):
            return {"error": "unauthorized"}, 401

        data = request.get_json(silent=True) or request.form
        text = (data.get("text") or data.get("body") or "").strip()
        if not text:
            return {"error": "empty reply"}, 400
        from_email = _extract_email(data.get("from") or data.get("email") or "")
        try:
            message_id = int(data.get("message_id")) if data.get("message_id") else None
        except (TypeError, ValueError):
            message_id = None

        conn = _conn()
        lead_id = None
        if message_id is not None:
            row = conn.execute("SELECT lead_id FROM messages WHERE id=?",
                               (message_id,)).fetchone()
            if row:
                lead_id = row["lead_id"]
        if lead_id is None and from_email:
            row = conn.execute(
                """SELECT l.id AS lead_id FROM contacts ct
                   JOIN leads l ON l.contact_id = ct.id
                   WHERE lower(ct.email) = ?
                   ORDER BY l.id DESC LIMIT 1""",
                (from_email,),
            ).fetchone()
            if row:
                lead_id = row["lead_id"]

        try:
            rid = reply_mod.ingest_reply(conn, message_id=message_id,
                                         lead_id=lead_id, text=text)
        except Exception as e:  # noqa: BLE001 - report, never 500 silently
            app.logger.warning("webhook reply ingest failed: %s", e)
            return {"error": "ingest_failed"}, 500
        rec = next((r for r in db.list_replies(conn) if r["id"] == rid), None)
        return {"reply_id": rid, "lead_id": lead_id,
                "sentiment": rec["sentiment"] if rec else None}, 201

    # -- engine runs (background jobs) -------------------------------------
    @app.route("/icp/<int:icp_id>/run", methods=["POST"])
    def icp_run(icp_id):
        """Kick a background engine job (run/detect/enrich) for an ICP.

        This is the route that makes the product self-serve: a web-only user
        starts the whole detect/score/enrich/draft pipeline from a button and
        polls /jobs/<id> for progress, never touching the CLI.
        """
        conn = _conn()
        rec = db.get_icp(conn, icp_id)
        if not rec:
            flash("That ICP no longer exists.", "error")
            return redirect(url_for("index"))
        kind = (request.form.get("kind") or "run").strip()
        if kind not in jobs.VALID_KINDS:
            flash("Unknown run type.", "error")
            return redirect(url_for("index"))
        params: dict = {}
        try:
            limit = int(request.form.get("limit") or 20)
        except (TypeError, ValueError):
            limit = 20
        params["limit"] = max(1, min(limit, 100))   # bound server-side (cost/throttle)
        channel = request.form.get("channel")
        if channel:
            params["channel"] = channel
        if request.form.get("no_enrich"):
            params["no_enrich"] = True
        if request.form.get("no_draft"):
            params["no_draft"] = True
        jobs.start_job(kind, icp_id=icp_id, params=params)
        flash(f"Started {kind} for \"{rec['name']}\". Watch the banner for progress.",
              "success")
        return redirect(url_for("index"))

    @app.route("/followups", methods=["POST"])
    def followups_run():
        """Background job: draft the next cadence step for unanswered leads."""
        jobs.start_job("followups", icp_id=None)
        flash("Drafting follow-ups for contacted, unanswered leads.", "success")
        return redirect(url_for("index"))

    @app.route("/jobs/<int:job_id>")
    def job_status(job_id):
        """JSON job state for the browser poller. 404 when the job is unknown."""
        job = db.get_job(_conn(), job_id)
        if not job:
            return {"error": "not found"}, 404
        return job

    # -- ICP management (self-serve) ---------------------------------------
    @app.route("/icps")
    def icps():
        conn = _conn()
        return render_template("icps.html", icps=db.list_icps(conn),
                               last_job=db.latest_job(conn), draft={})

    @app.route("/onboard", methods=["POST"])
    def onboard():
        """Draft an ICP from a website URL or a free-text description."""
        conn = _conn()
        url = (request.form.get("url") or "").strip()
        desc = (request.form.get("description") or "").strip()
        if url:
            # default fetch is onboard._safe_fetch (SSRF-guarded, validated redirects)
            draft = onboard_mod.draft_icp_from_url(url)
        elif desc:
            draft = onboard_mod.draft_icp_from_text(desc)
        else:
            flash("Paste a website URL or describe what you sell.", "error")
            return redirect(url_for("icps"))
        if draft.get("error"):
            flash(f"Could not build an ICP from that URL: {draft['error']}.", "error")
            return redirect(url_for("icps"))
        cfg = draft["config"]
        prefill = {f: ", ".join(cfg.get(f) or []) for f in _ICP_LIST_FIELDS}
        prefill["name"] = draft["name"]
        flash("Drafted an ICP from your site. Review the fields and click Create.",
              "success")
        return render_template("icps.html", icps=db.list_icps(conn),
                               last_job=db.latest_job(conn), draft=prefill)

    @app.route("/icps", methods=["POST"])
    def icp_create():
        conn = _conn()
        name = (request.form.get("name") or "").strip()
        if not name:
            flash("An ICP needs a name.", "error")
            return redirect(url_for("icps"))
        if db.get_icp_by_name(conn, name):
            # upsert would silently overwrite; "create" must not clobber.
            flash(f"An ICP named \"{name}\" already exists. Edit it instead.", "error")
            return redirect(url_for("icps"))
        db.upsert_icp(conn, name, _icp_cfg_from_form(request.form, name))
        flash(f"ICP \"{name}\" created. Hit Run now to start finding leads.", "success")
        return redirect(url_for("icps"))

    @app.route("/icp/<int:icp_id>/edit")
    def icp_edit_form(icp_id):
        rec = db.get_icp(_conn(), icp_id)
        if not rec:
            return "ICP not found", 404
        return render_template("icp_edit.html", icp=rec, fields=_ICP_LIST_FIELDS)

    @app.route("/icp/<int:icp_id>/edit", methods=["POST"])
    def icp_edit(icp_id):
        conn = _conn()
        rec = db.get_icp(conn, icp_id)
        if not rec:
            return redirect(url_for("icps"))
        name = (request.form.get("name") or "").strip() or rec["name"]
        # A rename onto another ICP's name hits the UNIQUE(name) constraint.
        clash = db.get_icp_by_name(conn, name)
        if clash and clash["id"] != icp_id:
            flash(f"An ICP named \"{name}\" already exists.", "error")
            return redirect(url_for("icp_edit_form", icp_id=icp_id))
        try:
            db.update_icp(conn, icp_id, name=name,
                          cfg=_icp_cfg_from_form(request.form, name))
        except sqlite3.IntegrityError:
            flash(f"An ICP named \"{name}\" already exists.", "error")
            return redirect(url_for("icp_edit_form", icp_id=icp_id))
        flash(f"ICP \"{name}\" updated.", "success")
        return redirect(url_for("icps"))

    @app.route("/icp/<int:icp_id>/activate", methods=["POST"])
    def icp_activate(icp_id):
        conn = _conn()
        rec = db.get_icp(conn, icp_id)
        if rec:
            db.set_icp_active(conn, icp_id, not rec["active"])
            flash(f"ICP \"{rec['name']}\" {'paused' if rec['active'] else 'activated'}.",
                  "success")
        return redirect(url_for("icps"))

    @app.route("/icp/<int:icp_id>/delete", methods=["POST"])
    def icp_delete(icp_id):
        conn = _conn()
        rec = db.get_icp(conn, icp_id)
        if not rec:
            return redirect(url_for("icps"))
        if db.delete_icp(conn, icp_id):
            flash(f"ICP \"{rec['name']}\" deleted.", "success")
        else:
            flash(f"Cannot delete \"{rec['name']}\": it has scored leads. "
                  "Pause it instead to keep the lead history.", "error")
        return redirect(url_for("icps"))

    # -- export + CRM (browser handoff to sales) ---------------------------
    def _filter_args():
        status = request.args.get("status") or None
        try:
            min_score = float(request.args.get("min_score", 0) or 0)
        except (TypeError, ValueError):
            min_score = 0.0
        q = (request.args.get("q") or "").strip()
        sort = request.args.get("sort") or "score"
        if sort not in db._LEAD_SORTS:
            sort = "score"
        return status, min_score, q, sort

    @app.route("/export.csv")
    def export_csv_route():
        """Stream leads as CSV, honoring the current status/min_score filter."""
        import csv as _csv_mod
        import io
        conn = _conn()
        status, min_score, q, sort = _filter_args()
        rows = db.list_leads(conn, status=status, min_score=min_score, q=q, sort=sort,
                             limit=100000)
        buf = io.StringIO()
        writer = _csv_mod.DictWriter(buf, fieldnames=export_mod.COLUMNS)
        writer.writeheader()
        for lead in rows:
            writer.writerow(export_mod._row_from_lead(lead))
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=prospector_leads.csv"})

    @app.route("/export.xlsx")
    def export_xlsx_route():
        """Stream leads as an XLSX workbook (honors min_score)."""
        import os
        import tempfile
        conn = _conn()
        status, min_score, q, sort = _filter_args()
        fd, path = tempfile.mkstemp(suffix=".xlsx")
        os.close(fd)
        try:
            export_mod.export_xlsx(conn, path, status=status, min_score=min_score,
                                   q=q, sort=sort)
            with open(path, "rb") as fh:
                data = fh.read()
        finally:
            try:
                os.remove(path)
            except OSError:
                pass
        return Response(
            data,
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": "attachment; filename=prospector_leads.xlsx"},
        )

    @app.route("/companies/add", methods=["POST"])
    def company_add():
        """Add a company you already want to target (no signal needed)."""
        conn = _conn()
        name = (request.form.get("name") or "").strip()
        icp_id = request.form.get("icp_id", type=int)
        if not name or not icp_id:
            flash("A company name and an ICP are required.", "error")
            return redirect(url_for("leads"))
        rec = db.get_icp(conn, icp_id)
        if not rec:
            flash("Unknown ICP.", "error")
            return redirect(url_for("leads"))
        cfg = dict(rec["config"])
        cfg["name"] = rec["name"]
        lead_id = pipeline.add_known_lead(conn, name=name,
                                          website=request.form.get("website"),
                                          icp_cfg=cfg, icp_id=icp_id)
        flash(f"Added \"{name}\". Run Enrich for this ICP to find a contact, "
              "then draft outreach.", "success")
        return redirect(url_for("lead", lead_id=lead_id) if lead_id
                        else url_for("leads"))

    @app.route("/import", methods=["POST"])
    def import_route():
        """Bulk-import a bring-your-own CSV/XLSX list, score each row against an
        ICP (merge-safe), then queue the existing free enrichment over them."""
        conn = _conn()
        icp_id = request.form.get("icp_id", type=int)
        if not icp_id:
            flash("Pick an ICP to import against.", "error")
            return redirect(url_for("leads"))
        rec = db.get_icp(conn, icp_id)
        if not rec:
            flash("Unknown ICP.", "error")
            return redirect(url_for("leads"))
        f = request.files.get("file")
        if not f or not (f.filename or "").strip():
            flash("Choose a CSV or XLSX file to import.", "error")
            return redirect(url_for("leads"))
        rows = import_mod.parse_rows(f.read(), f.filename)
        if not rows:
            flash("No rows found. Expected a CSV/XLSX with a company column.", "error")
            return redirect(url_for("leads"))
        cfg = dict(rec["config"])
        cfg["name"] = rec["name"]
        st = import_mod.import_rows(conn, rows, icp_cfg=cfg, icp_id=icp_id)
        # Queue the existing free enrichment (contact discovery + email + MX) over
        # the imported, contact-less rows. Draft-first: nothing is sent.
        jobs.start_job("enrich", icp_id=icp_id, params={"limit": max(st["leads"], 20)})
        msg = f"Imported {st['leads']} compan{'y' if st['leads'] == 1 else 'ies'}"
        if st["contacts"]:
            msg += f", {st['contacts']} with a contact"
        msg += ". Enrichment queued to find decision-makers."
        if st.get("truncated"):
            msg += f" (capped at {import_mod.MAX_ROWS} rows.)"
        flash(msg, "success")
        return redirect(url_for("leads"))

    @app.route("/export/crm/<target>", methods=["POST"])
    def export_crm(target):
        """Push qualified leads to a configured CRM (HubSpot/Pipedrive)."""
        conn = _conn()
        target = (target or "").lower()
        if target not in ("hubspot", "pipedrive"):
            flash(f"Unknown CRM target: {target}.", "error")
            return redirect(url_for("leads"))
        if not export_mod._crm_configured(target):
            flash(f"{target.title()} is not configured (missing API token). "
                  "Add it to .env to enable push.", "error")
            return redirect(url_for("leads"))
        try:
            min_score = float(request.form.get("min_score", 0) or 0)
        except (TypeError, ValueError):
            min_score = 0.0
        res = export_mod.sync_leads(conn, target=target, min_score=min_score)
        flash(f"Pushed {res.get('pushed', 0)}/{res.get('total', 0)} qualified leads "
              f"to {target.title()}.", "success")
        return redirect(url_for("leads"))

    # -- actions -----------------------------------------------------------
    @app.route("/lead/<int:lead_id>/draft", methods=["POST"])
    def draft(lead_id):
        conn = _conn()
        channel = request.form.get("channel", "email")
        try:
            # Bound the LLM call so a slow DeepSeek does not freeze the request.
            outreach.draft_for_lead(conn, lead_id, channel=channel,
                                    learnings=campaign.current_learnings(conn),
                                    timeout=45)
            flash(f"Draft generated ({channel}). Review it below before sending.",
                  "success")
        except outreach.SuppressedError:
            flash("This contact is on the do-not-contact list; no draft created.",
                  "error")
        except Exception as e:  # noqa: BLE001 - surface, never silently swallow
            app.logger.warning("draft failed for lead %s: %s", lead_id, e)
            flash(f"Could not generate the draft: {type(e).__name__}. "
                  "Check the LLM/search health on the dashboard.", "error")
        return redirect(url_for("lead", lead_id=lead_id))

    @app.route("/message/<int:msg_id>/<action>", methods=["POST"])
    def message_action(msg_id, action):
        conn = _conn()
        lead_id = request.form.get("lead_id", type=int)
        if action not in _MESSAGE_ACTIONS:
            # Ignore tampered/unknown actions; bounce back to the lead/index.
            return redirect(url_for("lead", lead_id=lead_id) if lead_id else url_for("index"))
        if action == "approve":
            db.update_message(conn, msg_id, status="approved")
            if lead_id:
                db.update_lead_status(conn, lead_id, "contacted")
        elif action == "sent":
            from datetime import datetime, timezone
            db.update_message(conn, msg_id, status="sent",
                              sent_at=datetime.now(timezone.utc).isoformat())
            if lead_id:
                db.update_lead_status(conn, lead_id, "contacted")
        elif action == "skip":
            db.update_message(conn, msg_id, status="skipped")
        flash(f"Message {action}.", "success")
        return redirect(url_for("lead", lead_id=lead_id) if lead_id else url_for("index"))

    @app.route("/lead/<int:lead_id>/suppress", methods=["POST"])
    def lead_suppress(lead_id):
        """Mark this lead's contact do-not-contact and disqualify the lead."""
        conn = _conn()
        ok = db.suppress_lead(conn, lead_id, reason="manual")
        db.update_lead_status(conn, lead_id, "disqualified", reason="do-not-contact")
        flash("Contact added to do-not-contact." if ok
              else "Lead disqualified (no email to suppress).", "success")
        return redirect(url_for("lead", lead_id=lead_id))

    @app.route("/message/<int:msg_id>/send-email", methods=["POST"])
    def message_send_email(msg_id):
        """Actually send an approved email via SMTP (gated by EMAIL_AUTOSEND)."""
        conn = _conn()
        lead_id = request.form.get("lead_id", type=int)
        back = url_for("lead", lead_id=lead_id) if lead_id else url_for("index")
        if not email_send.can_send():
            flash("Email sending is off. Set EMAIL_AUTOSEND=1 and SMTP_* in .env "
                  "to enable; until then, mark as sent after sending manually.", "error")
            return redirect(back)
        msg = db.get_message(conn, msg_id)
        if not msg or msg["channel"] != "email":
            flash("Only email messages can be sent here.", "error")
            return redirect(back)
        recipient = None
        if msg["lead_id"]:
            row = conn.execute(
                "SELECT ct.email AS email FROM leads l "
                "LEFT JOIN contacts ct ON ct.id=l.contact_id WHERE l.id=?",
                (msg["lead_id"],)).fetchone()
            recipient = row["email"] if row else None
        if not recipient:
            flash("No email address for this lead.", "error")
            return redirect(back)
        if db.is_suppressed(conn, recipient):
            flash("This contact is on the do-not-contact list.", "error")
            return redirect(back)
        try:
            from datetime import datetime, timezone
            email_send.send(recipient, msg["subject"], msg["body"])
            db.update_message(conn, msg_id, status="sent",
                              sent_at=datetime.now(timezone.utc).isoformat())
            if msg["lead_id"]:
                db.update_lead_status(conn, msg["lead_id"], "contacted")
            flash(f"Email sent to {recipient}.", "success")
        except Exception as e:  # noqa: BLE001
            flash(f"Send failed: {type(e).__name__}.", "error")
        return redirect(back)

    @app.route("/lead/<int:lead_id>/status", methods=["POST"])
    def lead_status(lead_id):
        conn = _conn()
        status = request.form.get("status", "new")
        # Only accept a known status; an invalid value is ignored (no write).
        if status in _LEAD_STATUSES:
            db.update_lead_status(conn, lead_id, status)
            flash(f"Lead marked {status}.", "success")
        else:
            flash("Unknown status.", "error")
        return redirect(url_for("lead", lead_id=lead_id))

    @app.route("/reply/<int:reply_id>/<action>", methods=["POST"])
    def reply_action(reply_id, action):
        conn = _conn()
        if action in ("approve", "sent", "discard"):
            mapping = {"approve": "approved", "sent": "sent", "discard": "discarded"}
            db.update_reply(conn, reply_id, draft_status=mapping[action])
            flash(f"Reply {mapping[action]}.", "success")
        return redirect(url_for("replies"))

    @app.route("/health")
    def health_json():
        """Live (cached) search/LLM health for the dashboard chip's JS enrichment."""
        return health.snapshot()

    @app.route("/healthz")
    def healthz():
        return {"ok": True, "stats": db.stats(_conn())}

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=config.WEB_PORT, debug=True)
