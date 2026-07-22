"""Bulk import of a bring-your-own company/contact list (P5.2).

The mirror of export.py: where export sends leads OUT, this brings a known
target list IN onto the existing free enrichment pipeline. Prospector had no import
path, so a curated account list could not enter the engine. We parse tolerantly
(CSV or XLSX, header aliases, BOM/odd delimiter, or a bare company list), then
reuse the merge-safe upsert + add_known_lead path so a re-import never duplicates
and every row scores against the chosen ICP. Contact discovery and email
verification are left to the queued enrich job (and P5.9 re-enrich): we store
what was given, mark provided emails 'unknown', and never fabricate a value.
"""

from __future__ import annotations

import csv
import io
import logging
import re

from . import db, pipeline

log = logging.getLogger("prospector.import")

MAX_ROWS = 5000  # safety valve against a giant upload; always surfaced, never silent

# canonical field -> accepted header aliases (compared after _canon strips spaces/punct)
_ALIASES = {
    "company":       ("company", "companyname", "name", "organization", "organisation",
                      "account", "accountname", "business", "employer", "org"),
    "website":       ("website", "url", "domain", "site", "web", "companywebsite",
                      "homepage", "link", "weburl"),
    "contact_name":  ("contact", "contactname", "fullname", "person", "contactperson",
                      "lead", "prospect", "decisionmaker"),
    "contact_title": ("title", "jobtitle", "role", "position"),
    "contact_email": ("email", "emailaddress", "contactemail", "mail", "workemail"),
}


def _canon(h: str) -> str:
    """Lowercase, drop all non-alphanumerics so 'Company Name' == 'companyname'."""
    return re.sub(r"[^a-z0-9]", "", (h or "").lower())


# --------------------------------------------------------------------------
# readers (CSV / XLSX) -> a list of trimmed string rows
# --------------------------------------------------------------------------
def _read_csv(data: bytes) -> list[list[str]]:
    text = data.decode("utf-8-sig", errors="replace")  # utf-8-sig eats a BOM
    if not text.strip():
        return []
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    rows = []
    for raw in csv.reader(io.StringIO(text), dialect):
        cells = [(c or "").strip() for c in raw]
        if any(cells):
            rows.append(cells)
    return rows


def _read_xlsx(data: bytes) -> list[list[str]]:
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        ws = wb.active
        rows = []
        for raw in ws.iter_rows(values_only=True):
            cells = [("" if c is None else str(c)).strip() for c in raw]
            if any(cells):
                rows.append(cells)
        return rows
    finally:
        wb.close()


def _map_columns(headers: list[str]) -> tuple[dict, bool]:
    """Map row-0 cells to canonical fields. Returns (colmap, header_matched)
    where header_matched is True iff at least one alias matched a cell (the
    company->0 fallback does NOT count as a match)."""
    canon = [_canon(h) for h in headers]
    colmap: dict = {}
    matched = False
    for field, aliases in _ALIASES.items():
        for i, h in enumerate(canon):
            if h in aliases and field not in colmap:
                colmap[field] = i
                matched = True
                break
    colmap.setdefault("company", 0)  # tolerant fallback: first column is the company
    return colmap, matched


def _row_from(raw: list[str], colmap: dict) -> dict:
    def get(field):
        i = colmap.get(field)
        if i is None or i >= len(raw):
            return None
        return (raw[i] or "").strip() or None
    return {
        "company": get("company"),
        "website": get("website"),
        "contact_name": get("contact_name"),
        "contact_title": get("contact_title"),
        "contact_email": get("contact_email"),
    }


def parse_rows(data: bytes, filename: str) -> list[dict]:
    """Parse an uploaded CSV/XLSX into normalized rows. Never raises: a bad file
    or empty sheet yields []. Rows without a company name are dropped."""
    name = (filename or "").lower()
    try:
        table = _read_xlsx(data) if name.endswith((".xlsx", ".xlsm")) else _read_csv(data)
    except Exception as e:  # noqa: BLE001 - a malformed upload is data, not a crash
        log.warning("import parse failed for %r: %s", filename, type(e).__name__)
        return []
    if not table:
        return []
    colmap, header_matched = _map_columns(table[0])
    # Only consume row 0 as a header when an alias actually matched it. With no
    # recognized header, treat ALL rows as data so a bare one-company-per-line
    # list never silently loses its first company.
    body = table[1:] if header_matched else table
    out = []
    for raw in body:
        row = _row_from(raw, colmap)
        if row.get("company"):
            out.append(row)
        if len(out) >= MAX_ROWS:
            break
    return out


# --------------------------------------------------------------------------
# import (merge-safe, reuses the add_known_lead path)
# --------------------------------------------------------------------------
def import_rows(conn, rows: list[dict], *, icp_cfg: dict, icp_id: int | None) -> dict:
    """Upsert each row's company + optional contact, score it as a lead against
    the ICP, and return a stats summary. Idempotent: a re-import resolves to the
    same company/lead (same dedup key as add_known_lead: name + NULL domain)."""
    leads = contacts = skipped = 0
    for row in rows:
        name = (row.get("company") or "").strip()
        if not name:
            skipped += 1
            continue
        website = row.get("website")
        cid = db.upsert_company(conn, {"name": name, "website": website, "source": "import"})
        cname = (row.get("contact_name") or "").strip()
        if cname:
            db.upsert_contact(conn, {
                "company_id": cid, "name": cname,
                "title": row.get("contact_title"),
                "email": row.get("contact_email"),
                "email_status": "unknown",  # provided emails are unverified until enrich
                "source": "import",
            })
            contacts += 1
        lead_id = pipeline.add_known_lead(conn, name=name, website=website,
                                          icp_cfg=icp_cfg, icp_id=icp_id)
        if lead_id:
            leads += 1
    return {"rows": len(rows), "leads": leads, "contacts": contacts,
            "skipped": skipped, "truncated": len(rows) >= MAX_ROWS}
