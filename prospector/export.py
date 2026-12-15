"""CRM export + sync for Prospector leads.

Free-first: CSV and XLSX exports work with zero external dependencies beyond
openpyxl (already vendored). CRM push (HubSpot / Pipedrive) is strictly
key-gated: with no token configured the push functions are no-ops returning
False, so offline runs and tests never touch the network.

Client-facing rules honoured here:
- No em-dash or en-dash anywhere in emitted cells or sheet names.
- Unknown / empty values render as "n/a" (never fabricated).
- Sheet names contain plain hyphens only (in practice just "Leads").
"""

from __future__ import annotations

import csv
import logging
import re

from . import config, db, enrich

log = logging.getLogger("prospector.export")

# Logical export columns. The order here is the column order in CSV + XLSX.
COLUMNS = [
    "company",
    "website",
    "domain",
    "industry",
    "contact",
    "title",
    "linkedin",
    "email",
    "email_confidence",
    "service_requirement",
    "buying_intent_signal",
    "evidence_url",
    "signal_date",
    "qualification_score",
    "qualification_reason",
    "score",
    "signal_kind",
    "signal_title",
    "signal_url",
    "status",
    "reason",
]

# Characters that must never appear in client-facing text.
_EM_DASH = "—"
_EN_DASH = "–"
_PLACEHOLDER = "n/a"

# Full set of banned unicode dashes/bars that must be folded to a plain hyphen:
# em-dash U+2014, en-dash U+2013, figure-dash U+2012, horizontal-bar U+2015,
# minus-sign U+2212. ASCII hyphen-minus is left untouched.
_BANNED_DASHES = re.compile("[—–‒―−]")


def _clean(value) -> str:
    """Render a cell value as a dash-free string, blanks become "n/a"."""
    if value is None:
        return _PLACEHOLDER
    text = str(value).strip()
    if text == "":
        return _PLACEHOLDER
    # Replace the full banned-dash set with a plain hyphen so no client-facing
    # artifact ever carries an em/en/figure-dash, horizontal-bar or minus-sign.
    text = _BANNED_DASHES.sub("-", text)
    # Neutralize spreadsheet formula injection (CWE-1236). Company/contact/signal
    # values come from untrusted scraped headlines + search results; a cell whose
    # value begins with =, +, -, @ (optionally after a leading tab/CR/LF) is
    # executed as a LIVE formula by Excel/LibreOffice (=WEBSERVICE/=HYPERLINK
    # exfil, =cmd|... DDE). Prefix with a single quote so it renders as text.
    stripped = text.lstrip("\t\r\n")
    if stripped and stripped[0] in ("=", "+", "-", "@"):
        text = "'" + text
    return text


def _row_from_lead(lead: dict) -> dict:
    """Map a db.list_leads row (with its joined aliases) to export columns.

    list_leads returns company_name / contact_name / contact_email /
    contact_title plus signal_* and status / reason. score may be a float.
    Everything is passed through _clean so empties become "n/a".
    """
    score = lead.get("score")
    if score is not None:
        # Keep scores compact and dash-free; round floats to one decimal.
        try:
            score = round(float(score), 1)
        except (TypeError, ValueError):
            score = None
    return {
        "company": _clean(lead.get("company_name")),
        "website": _clean(lead.get("website")),
        "domain": _clean(lead.get("domain")),
        "industry": _clean(lead.get("industry")),
        "contact": _clean(lead.get("contact_name")),
        "title": _clean(lead.get("contact_title")),
        "linkedin": _clean(lead.get("contact_linkedin")),
        "email": _clean(lead.get("contact_email")),
        "email_confidence": _clean(
            enrich.email_status_label(lead.get("contact_email_status"))
            if lead.get("contact_email") else None
        ),
        "service_requirement": _clean(
            lead.get("signal_summary") or lead.get("signal_title")
        ),
        "buying_intent_signal": _clean(
            lead.get("signal_title") or lead.get("signal_summary")
        ),
        "evidence_url": _clean(lead.get("signal_url")),
        "signal_date": _clean(lead.get("signal_date")),
        "qualification_score": _clean(score),
        "qualification_reason": _clean(lead.get("reason")),
        "score": _clean(score),
        "signal_kind": _clean(lead.get("signal_kind")),
        "signal_title": _clean(lead.get("signal_title")),
        "signal_url": _clean(lead.get("signal_url")),
        "status": _clean(lead.get("status")),
        "reason": _clean(lead.get("reason")),
    }


def _fetch_leads(conn, *, status=None, min_score=0, q="", sort="score",
                 limit=100000) -> list[dict]:
    return db.list_leads(conn, status=status, min_score=min_score, q=q, sort=sort,
                         limit=limit)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def export_csv(conn, path: str, *, status=None, min_score=0, q="", sort="score") -> int:
    """Write leads to a CSV file. Returns the number of data rows written.

    Columns: company, domain, industry, contact, title, email, score,
    signal_kind, signal_title, signal_url, status, reason. Empty cells become
    "n/a". No em/en-dash is ever emitted. ``q``/``sort`` mirror the on-screen
    leads filter so an exported file matches the filtered view.
    """
    leads = _fetch_leads(conn, status=status, min_score=min_score, q=q, sort=sort)
    count = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for lead in leads:
            writer.writerow(_row_from_lead(lead))
            count += 1
    log.info("export_csv wrote %d rows to %s", count, path)
    return count


# ---------------------------------------------------------------------------
# XLSX
# ---------------------------------------------------------------------------
def export_xlsx(conn, path: str, *, status=None, min_score=0, q="", sort="score") -> str:
    """Write leads to an XLSX workbook (single sheet "Leads"). Returns path.

    Bold + frozen header row, autosize-ish column widths, empty cells "n/a",
    no dashes anywhere (sheet name "Leads" is already dash-free). ``status``,
    ``q`` and ``sort`` mirror the on-screen leads filter (parity with export_csv)
    so the browser XLSX download matches exactly what the user sees.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Font

    leads = _fetch_leads(conn, status=status, min_score=min_score, q=q, sort=sort)

    wb = Workbook()
    ws = wb.active
    ws.title = "Leads"  # dash-free sheet name

    # Header row.
    ws.append(COLUMNS)
    bold = Font(bold=True)
    for cell in ws[1]:
        cell.font = bold

    # Freeze the header so it stays visible when scrolling.
    ws.freeze_panes = "A2"

    # Track max content width per column for an autosize-ish pass.
    widths = {col: len(col) for col in COLUMNS}

    for lead in leads:
        row = _row_from_lead(lead)
        values = [row[col] for col in COLUMNS]
        ws.append(values)
        for col, val in zip(COLUMNS, values):
            widths[col] = max(widths[col], len(str(val)))

    # Apply column widths (cap so a long reason/url does not explode the sheet).
    for idx, col in enumerate(COLUMNS, start=1):
        from openpyxl.utils import get_column_letter

        letter = get_column_letter(idx)
        ws.column_dimensions[letter].width = min(widths[col] + 2, 60)

    wb.save(path)
    log.info("export_xlsx wrote %d rows to %s", len(leads), path)
    return path


# ---------------------------------------------------------------------------
# CRM push (key-gated, never raise)
# ---------------------------------------------------------------------------
def push_lead_to_hubspot(lead: dict) -> bool:
    """Create a contact (and best-effort company) in HubSpot CRM v3.

    No-op returning False when HUBSPOT_TOKEN is unset. Network errors are
    swallowed (never raise) and reported as False.
    """
    token = config.HUBSPOT_TOKEN
    if not token:
        return False
    try:
        import requests

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        row = _row_from_lead(lead) if "company_name" in lead else None

        def _val(key, alt):
            # Accept both raw list_leads rows and pre-mapped export rows.
            if row is not None:
                v = row.get(key)
            else:
                v = lead.get(key, lead.get(alt))
            if v in (None, "", _PLACEHOLDER):
                return None
            return v

        email = _val("email", "contact_email")
        contact_name = _val("contact", "contact_name")
        company = _val("company", "company_name")

        first = last = None
        if contact_name:
            parts = contact_name.split()
            first = parts[0]
            last = " ".join(parts[1:]) or None

        contact_props = {}
        if email:
            contact_props["email"] = email
        if first:
            contact_props["firstname"] = first
        if last:
            contact_props["lastname"] = last
        if company:
            contact_props["company"] = company
        if _val("title", "contact_title"):
            contact_props["jobtitle"] = _val("title", "contact_title")

        r = requests.post(
            "https://api.hubapi.com/crm/v3/objects/contacts",
            json={"properties": contact_props},
            headers=headers,
            timeout=30,
        )
        ok = r.status_code in (200, 201, 409)  # 409 = already exists

        # Best-effort company object; failure here never fails the contact push.
        if company:
            try:
                requests.post(
                    "https://api.hubapi.com/crm/v3/objects/companies",
                    json={"properties": {"name": company,
                                         "domain": _val("domain", "domain") or ""}},
                    headers=headers,
                    timeout=30,
                )
            except Exception:  # noqa: BLE001 - best effort, never raise
                pass
        return ok
    except Exception as e:  # noqa: BLE001 - never raise out of a push
        log.warning("push_lead_to_hubspot failed: %s", e)
        return False


def push_lead_to_pipedrive(lead: dict) -> bool:
    """Create a person (and best-effort organization) via the Pipedrive API.

    No-op returning False unless both PIPEDRIVE_TOKEN and PIPEDRIVE_DOMAIN are
    set. Network errors are swallowed (never raise).
    """
    token = config.PIPEDRIVE_TOKEN
    domain = config.PIPEDRIVE_DOMAIN
    if not (token and domain):
        return False
    try:
        import requests

        base = f"https://{domain}.pipedrive.com/api/v1"
        row = _row_from_lead(lead) if "company_name" in lead else None

        def _val(key, alt):
            if row is not None:
                v = row.get(key)
            else:
                v = lead.get(key, lead.get(alt))
            if v in (None, "", _PLACEHOLDER):
                return None
            return v

        org_id = None
        company = _val("company", "company_name")
        if company:
            try:
                ro = requests.post(
                    f"{base}/organizations",
                    params={"api_token": token},
                    json={"name": company},
                    timeout=30,
                )
                if ro.status_code in (200, 201):
                    org_id = (ro.json().get("data") or {}).get("id")
            except Exception:  # noqa: BLE001 - best effort
                org_id = None

        person_name = _val("contact", "contact_name") or company
        if not person_name:
            return False
        payload = {"name": person_name}
        email = _val("email", "contact_email")
        if email:
            payload["email"] = [email]
        if org_id:
            payload["org_id"] = org_id

        rp = requests.post(
            f"{base}/persons",
            params={"api_token": token},
            json=payload,
            timeout=30,
        )
        return rp.status_code in (200, 201)
    except Exception as e:  # noqa: BLE001 - never raise out of a push
        log.warning("push_lead_to_pipedrive failed: %s", e)
        return False


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
def sync_leads(conn, *, target="csv", path=None, min_score=0) -> dict:
    """Dispatch an export/sync to the requested target.

    target="csv"       -> export_csv (path required, defaults to data dir)
    target="xlsx"      -> export_xlsx
    target="hubspot"   -> push each qualified lead to HubSpot
    target="pipedrive" -> push each qualified lead to Pipedrive

    Returns a stats dict describing what happened.
    """
    target = (target or "csv").lower()

    if target == "csv":
        out = path or str(config.DATA_DIR / "prospector_leads.csv")
        rows = export_csv(conn, out, min_score=min_score)
        return {"target": "csv", "path": out, "rows": rows}

    if target in ("xlsx", "excel"):
        out = path or str(config.DATA_DIR / "prospector_leads.xlsx")
        out = export_xlsx(conn, out, min_score=min_score)
        return {"target": "xlsx", "path": out, "rows": _count(conn, min_score)}

    if target in ("hubspot", "pipedrive"):
        leads = db.list_leads(conn, status="qualified", min_score=min_score, limit=100000)
        pusher = push_lead_to_hubspot if target == "hubspot" else push_lead_to_pipedrive
        pushed = failed = 0
        for lead in leads:
            if pusher(lead):
                pushed += 1
            else:
                failed += 1
        return {
            "target": target,
            "total": len(leads),
            "pushed": pushed,
            "failed": failed,
            "configured": _crm_configured(target),
        }

    return {"target": target, "error": "unknown target", "rows": 0}


def _count(conn, min_score) -> int:
    return len(db.list_leads(conn, min_score=min_score, limit=100000))


def _crm_configured(target: str) -> bool:
    if target == "hubspot":
        return bool(config.HUBSPOT_TOKEN)
    if target == "pipedrive":
        return bool(config.PIPEDRIVE_TOKEN and config.PIPEDRIVE_DOMAIN)
    return False
