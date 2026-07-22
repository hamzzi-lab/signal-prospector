"""SQLite storage layer for Prospector.

Models the full prospecting data flow:

  icp_profiles -> companies -> contacts
                    |             |
                    +--> signals (buying intent, deduped by kind+url)
                    |
                    +--> leads (a scored company/contact in the context of an ICP)
                              |
                              +--> messages (signal-aware outreach drafts/sends)
                                        |
                                        +--> replies (inbound + AI draft reply)

  campaigns        groups leads + messages under a channel/goal
  learnings        rolling "what converts" knobs fed back into generation
  runs             audit of detection/pipeline runs

Everything is fail-soft and idempotent: inserts dedup on natural keys so a
re-run never doubles rows. Unknown values are stored as NULL (never fabricated).
"""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime, timezone

from . import config


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_name(name: str) -> str:
    name = (name or "").lower().strip()
    # keep latin + arabic + digits; drop the rest
    return re.sub(r"[^a-z0-9؀-ۿ]", "", name)


SCHEMA = """
CREATE TABLE IF NOT EXISTS icp_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    config TEXT NOT NULL,              -- JSON: titles, industries, sizes, geos, keywords, exclusions
    active INTEGER DEFAULT 1,
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS companies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    name_normalized TEXT,
    domain TEXT,
    website TEXT,
    industry TEXT,
    size_estimate TEXT,               -- e.g. "11-50", "201-500"
    hq_geo TEXT,
    linkedin_url TEXT,
    description TEXT,
    source TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now')),
    UNIQUE(name_normalized, domain)
);

CREATE TABLE IF NOT EXISTS contacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id INTEGER NOT NULL REFERENCES companies(id),
    name TEXT NOT NULL,
    title TEXT,
    seniority TEXT,                   -- c_suite / vp / director / manager / other
    email TEXT,
    email_status TEXT DEFAULT 'unknown',  -- unknown / guessed / verified / risky / invalid
    phone TEXT,
    linkedin_url TEXT,
    language TEXT DEFAULT 'en',
    source TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    UNIQUE(company_id, name)
);

CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id INTEGER REFERENCES companies(id),
    contact_id INTEGER REFERENCES contacts(id),
    kind TEXT NOT NULL,               -- funding / job_change / hiring / competitor_engagement /
                                      -- post_engagement / news / leadership_change / expansion / tech_adoption
    title TEXT,
    summary TEXT,
    url TEXT,
    source TEXT,                      -- which detector / platform
    signal_date TEXT,                 -- when the event happened (ISO, best-effort)
    detected_at TEXT DEFAULT (datetime('now')),
    strength REAL DEFAULT 0.5,        -- 0..1 base intent weight for this kind/instance
    raw TEXT,                         -- JSON blob of the raw record
    UNIQUE(kind, url)
);

CREATE TABLE IF NOT EXISTS leads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    company_id INTEGER NOT NULL REFERENCES companies(id),
    contact_id INTEGER REFERENCES contacts(id),
    icp_id INTEGER REFERENCES icp_profiles(id),
    score REAL DEFAULT 0,             -- 0..100 composite
    icp_match REAL DEFAULT 0,         -- 0..1
    signal_score REAL DEFAULT 0,      -- 0..1
    recency_score REAL DEFAULT 0,     -- 0..1
    top_signal_id INTEGER REFERENCES signals(id),
    status TEXT DEFAULT 'new',        -- new / qualified / contacted / replied / booked / disqualified
    reason TEXT,                      -- human-readable scoring rationale
    created_at TEXT DEFAULT (datetime('now')),
    updated_at TEXT DEFAULT (datetime('now')),
    UNIQUE(company_id, contact_id, icp_id)
);

CREATE TABLE IF NOT EXISTS campaigns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    icp_id INTEGER REFERENCES icp_profiles(id),
    channel TEXT DEFAULT 'email',     -- email / linkedin
    goal TEXT,
    settings TEXT,                    -- JSON
    status TEXT DEFAULT 'active',
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lead_id INTEGER NOT NULL REFERENCES leads(id),
    campaign_id INTEGER REFERENCES campaigns(id),
    signal_id INTEGER REFERENCES signals(id),
    channel TEXT DEFAULT 'email',
    step INTEGER DEFAULT 1,
    subject TEXT,
    body TEXT,
    language TEXT DEFAULT 'en',
    status TEXT DEFAULT 'draft',      -- draft / approved / sent / skipped / failed
    variant TEXT,                     -- A/B label for optimization
    sent_at TEXT,
    opened INTEGER DEFAULT 0,
    replied INTEGER DEFAULT 0,
    reply_sentiment TEXT,             -- positive / neutral / negative / objection
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS replies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER REFERENCES messages(id),
    lead_id INTEGER REFERENCES leads(id),
    channel TEXT DEFAULT 'email',
    text TEXT,
    received_at TEXT DEFAULT (datetime('now')),
    sentiment TEXT,
    draft_reply TEXT,
    draft_status TEXT DEFAULT 'pending',  -- pending / approved / sent / discarded
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS learnings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT DEFAULT 'global',
    key TEXT NOT NULL,
    value TEXT,                       -- JSON
    metric REAL,
    sample_size INTEGER DEFAULT 0,
    updated_at TEXT DEFAULT (datetime('now')),
    UNIQUE(scope, key)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT,
    started_at TEXT,
    finished_at TEXT,
    stats TEXT
);

CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,               -- run / detect / enrich (browser-triggered)
    icp_id INTEGER,                   -- not a FK: a job is an audit row that must
                                      -- survive (and report) a deleted ICP
    status TEXT DEFAULT 'queued',     -- queued / running / done / error
    params TEXT,                      -- JSON of run params
    stats TEXT,                       -- JSON result
    error TEXT,
    created_at TEXT DEFAULT (datetime('now')),
    started_at TEXT,
    finished_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_signals_company ON signals(company_id);
CREATE INDEX IF NOT EXISTS idx_signals_detected ON signals(detected_at);
CREATE INDEX IF NOT EXISTS idx_leads_score ON leads(score DESC);
CREATE INDEX IF NOT EXISTS idx_leads_status ON leads(status);
CREATE INDEX IF NOT EXISTS idx_messages_lead ON messages(lead_id);
-- One DRAFT per (lead, step, channel): stops two concurrent followups sweeps
-- (nightly cron + a web click in the same minute) from double-drafting the same
-- step, while keeping email + linkedin as independent drafts (idempotency is
-- per channel). Partial (status='draft') so sent/approved history + A/B
-- fixtures are unconstrained.
CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_draft_step
    ON messages(lead_id, step, channel) WHERE status='draft';
CREATE TABLE IF NOT EXISTS suppressions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    value TEXT NOT NULL UNIQUE,       -- normalized email or domain
    kind TEXT DEFAULT 'email',        -- email / domain
    reason TEXT,
    created_at TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_contacts_company ON contacts(company_id);
CREATE INDEX IF NOT EXISTS idx_jobs_id ON jobs(id DESC);
-- At most one active (queued or running) job per (kind, icp): the atomic
-- backstop for the anti-stampede guard (a double-click cannot create two).
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_active
    ON jobs(kind, icp_id) WHERE status IN ('queued','running');
"""


def init_db(path: str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    # The web request thread, the background job thread, and the nightly cron all
    # write to this file. busy_timeout makes a writer retry (up to 30s) instead of
    # raising "database is locked" -> a raw 500 on an Approve that collides with a run.
    conn.execute("PRAGMA busy_timeout=30000")
    # NORMAL is safe under WAL (durable across app crashes, only risks the last
    # txn on an OS/power loss) and avoids an fsync per commit -> much less lock
    # contention between the web, the job thread, and the nightly cron.
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    _ensure_columns(conn)
    conn.commit()
    return conn


# Additive column migrations for DBs created before a column existed. The base
# schema uses CREATE TABLE IF NOT EXISTS, which never adds columns to an existing
# table, so new nullable columns are backfilled here (idempotent via table_info).
_ADDED_COLUMNS: dict[str, dict[str, str]] = {
    # signal lifecycle markers (processed-at-most-once, cost-bounded passes)
    "signals": {
        "deepened_at": "TEXT",          # P3.4 deep-extraction attempted (NULL = pending)
        "company_resolved_at": "TEXT",  # P3.3 social company-resolution attempted
    },
}


def _safe_add_column(conn, table: str, col: str, decl: str) -> None:
    """ADD COLUMN, tolerant of a lost migration race. Two connections may both
    pass a table_info pre-check and both ALTER; the loser hits 'duplicate column
    name', which is benign and swallowed. Any other OperationalError re-raises."""
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    except sqlite3.OperationalError as e:
        if "duplicate column name" not in str(e).lower():
            raise


def _ensure_columns(conn) -> None:
    for table, cols in _ADDED_COLUMNS.items():
        for col, decl in cols.items():
            _safe_add_column(conn, table, col, decl)


# --------------------------------------------------------------------------
# ICP profiles
# --------------------------------------------------------------------------
def upsert_icp(conn, name: str, cfg: dict, active: bool = True) -> int:
    row = conn.execute("SELECT id FROM icp_profiles WHERE name=?", (name,)).fetchone()
    payload = json.dumps(cfg, ensure_ascii=False)
    if row:
        conn.execute(
            "UPDATE icp_profiles SET config=?, active=?, updated_at=? WHERE id=?",
            (payload, int(active), _now(), row["id"]),
        )
        conn.commit()
        return row["id"]
    cur = conn.execute(
        "INSERT INTO icp_profiles (name, config, active) VALUES (?,?,?)",
        (name, payload, int(active)),
    )
    conn.commit()
    return cur.lastrowid


def get_icp(conn, icp_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM icp_profiles WHERE id=?", (icp_id,)).fetchone()
    if not row:
        return None
    d = dict(row)
    d["config"] = json.loads(d["config"])
    return d


def get_icp_by_name(conn, name: str) -> dict | None:
    row = conn.execute("SELECT id FROM icp_profiles WHERE name=?", (name,)).fetchone()
    return get_icp(conn, row["id"]) if row else None


def update_icp(conn, icp_id: int, *, name: str | None = None,
               cfg: dict | None = None, active: bool | None = None) -> bool:
    """Update an ICP by id (supports rename, unlike the name-keyed upsert)."""
    sets, vals = [], []
    if name is not None:
        sets.append("name=?")
        vals.append(name)
    if cfg is not None:
        sets.append("config=?")
        vals.append(json.dumps(cfg, ensure_ascii=False))
    if active is not None:
        sets.append("active=?")
        vals.append(int(active))
    if not sets:
        return False
    sets.append("updated_at=?")
    vals.append(_now())
    vals.append(icp_id)
    cur = conn.execute(f"UPDATE icp_profiles SET {','.join(sets)} WHERE id=?", vals)
    conn.commit()
    return cur.rowcount > 0


def set_icp_active(conn, icp_id: int, active: bool) -> None:
    conn.execute("UPDATE icp_profiles SET active=?, updated_at=? WHERE id=?",
                 (int(active), _now(), icp_id))
    conn.commit()


def delete_icp(conn, icp_id: int) -> bool:
    """Delete an ICP, but only when no lead references it.

    Leads carry the ICP they were scored under; deleting an ICP with history
    would orphan or break them. We refuse and let the caller suggest deactivating
    (active=0) instead, which hides it without losing the lead lineage.
    """
    # Refuse if ANY table references this ICP (leads carry scoring history; a
    # campaign would FK-fail on delete). Either blocks the delete -> "pause instead".
    for table in ("leads", "campaigns"):
        if conn.execute(f"SELECT 1 FROM {table} WHERE icp_id=? LIMIT 1",
                        (icp_id,)).fetchone():
            return False
    conn.execute("DELETE FROM icp_profiles WHERE id=?", (icp_id,))
    conn.commit()
    return True


def list_icps(conn, active_only: bool = False) -> list[dict]:
    q = "SELECT * FROM icp_profiles"
    if active_only:
        q += " WHERE active=1"
    q += " ORDER BY id"
    out = []
    for row in conn.execute(q).fetchall():
        d = dict(row)
        d["config"] = json.loads(d["config"])
        out.append(d)
    return out


# --------------------------------------------------------------------------
# Companies / contacts
# --------------------------------------------------------------------------
def upsert_company(conn, data: dict) -> int:
    name = (data.get("name") or "").strip()
    norm = normalize_name(name)
    domain = (data.get("domain") or "").strip().lower() or None
    row = conn.execute(
        "SELECT id FROM companies WHERE name_normalized=? AND domain IS ?",
        (norm, domain),
    ).fetchone()
    if row:
        # enrich missing fields only (never clobber known data with blanks)
        sets, vals = [], []
        for k in ("website", "industry", "size_estimate", "hq_geo", "linkedin_url", "description"):
            v = data.get(k)
            if v:
                sets.append(f"{k}=COALESCE(NULLIF({k},''), ?)")
                vals.append(v)
        if sets:
            sets.append("updated_at=?")
            vals.append(_now())
            vals.append(row["id"])
            conn.execute(f"UPDATE companies SET {','.join(sets)} WHERE id=?", vals)
            conn.commit()
        return row["id"]
    cur = conn.execute(
        """INSERT INTO companies (name,name_normalized,domain,website,industry,size_estimate,
           hq_geo,linkedin_url,description,source) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (name, norm, domain, data.get("website"), data.get("industry"),
         data.get("size_estimate"), data.get("hq_geo"), data.get("linkedin_url"),
         data.get("description"), data.get("source")),
    )
    conn.commit()
    return cur.lastrowid


def get_company(conn, company_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM companies WHERE id=?", (company_id,)).fetchone()
    return dict(row) if row else None


def update_company_firmographics(conn, company_id: int, **fields) -> None:
    """Fill blank firmographic fields by id (enrich-only: never clobber known data)."""
    allowed = ("industry", "size_estimate", "hq_geo", "linkedin_url", "description")
    sets, vals = [], []
    for k in allowed:
        v = fields.get(k)
        if v:
            sets.append(f"{k}=COALESCE(NULLIF({k},''), ?)")
            vals.append(v)
    if not sets:
        return
    sets.append("updated_at=?")
    vals.append(_now())
    vals.append(company_id)
    conn.execute(f"UPDATE companies SET {','.join(sets)} WHERE id=?", vals)
    conn.commit()


def find_company(conn, name: str) -> dict | None:
    row = conn.execute(
        "SELECT * FROM companies WHERE name_normalized=?", (normalize_name(name),)
    ).fetchone()
    return dict(row) if row else None


def _name_tokens(name: str) -> list[str]:
    """Lowercased alphanumeric tokens (keeps Arabic). 'Dar Al-Arkan' -> [dar, al, arkan]."""
    return [t for t in re.split(r"[^a-z0-9؀-ۿ]+", (name or "").lower()) if t]


# Tokens that are not distinctive enough to anchor a company-identity merge. A
# subset made only of these ("Economic City", "Real Estate Co") must never fuse
# unrelated companies. Industry/legal-form/geo words live here.
_GENERIC_TOKENS = frozenset({
    "real", "estate", "properties", "property", "holding", "holdings", "group",
    "co", "company", "companies", "development", "developments", "developer",
    "project", "projects", "investment", "investments", "international", "global",
    "city", "economic", "saudi", "arabia", "arabian", "the", "for", "and", "al",
    "capital", "ventures", "industries", "industrial", "trading", "contracting",
    "est", "establishment", "corp", "corporation", "llc", "plc", "jsc", "pjsc",
    "wll", "ltd", "limited", "urban", "general", "national", "united", "new",
})

_FUZZY_MIN_LEN = 6   # only tokens this long may match fuzzily; shorter must be exact
                     # (a 1-char diff in a short token is a different word, e.g. sumo/sumou)


def _distinctive(tokens: list[str]) -> list[str]:
    """Tokens long enough AND not generic to anchor an identity match."""
    return [t for t in tokens if len(t) >= 4 and t not in _GENERIC_TOKENS]


def find_company_fuzzy(conn, name: str, *, min_token_ratio: int = 90) -> dict | None:
    """Find an existing company whose name is a near-duplicate of ``name`` (P3.5).

    A match requires one name's tokens to be a (fuzzy) SUBSET of the other's --
    e.g. 'Qetaifan' matches 'Qetaifan Projects'. Three safety gates prevent fusing
    genuinely different orgs (the merge corrupts which company a signal belongs to):
      1. SUBSET containment, so 'Qetaifan Projects' and 'Qetaifan Island' (neither a
         subset of the other) never merge despite sharing a token.
      2. The subset side must carry a DISTINCTIVE token (length >= 4 and not a
         generic industry/legal/geo word), so 'Economic City' or 'Real Estate Co'
         cannot vacuum unrelated companies.
      3. Fuzzy token-equality applies ONLY to tokens >= 6 chars (rapidfuzz ratio);
         shorter tokens must match exactly, so 'Sumo' never fuses 'Sumou'.
    Deterministic (lowest id wins on multiple candidates). Returns match or None.
    """
    q = _name_tokens(name)
    if not q or not _distinctive(q):
        return None
    from rapidfuzz import fuzz

    def _token_eq(a: str, b: str) -> bool:
        if a == b:
            return True
        if len(a) >= _FUZZY_MIN_LEN and len(b) >= _FUZZY_MIN_LEN:
            return fuzz.ratio(a, b) >= min_token_ratio
        return False

    def _fuzzy_subset(small: list[str], large: list[str]) -> bool:
        return all(any(_token_eq(st, lt) for lt in large) for st in small)

    for row in conn.execute("SELECT * FROM companies ORDER BY id").fetchall():
        c = _name_tokens(row["name"])
        if not c:
            continue
        small, large = (q, c) if len(q) <= len(c) else (c, q)
        # the subset side must itself carry a distinctive token
        if not _distinctive(small):
            continue
        if _fuzzy_subset(small, large):
            return dict(row)
    return None


# email_status ranking: a contact's email may only be replaced by one with a
# better (more trustworthy) deliverability status. "invalid" ranks below the
# "unknown" default so a real (if unverified) address is never overwritten by a
# domain that does not exist.
_EMAIL_STATUS_RANK = {"verified": 4, "risky": 3, "guessed": 2, "unknown": 1, "invalid": 0}


def _email_status_rank(status: str | None) -> int:
    return _EMAIL_STATUS_RANK.get((status or "unknown"), 1)


def upsert_contact(conn, data: dict) -> int:
    row = conn.execute(
        "SELECT id, email, email_status FROM contacts WHERE company_id=? AND name=?",
        (data["company_id"], data["name"]),
    ).fetchone()
    if row:
        # enrich-only: never clobber known/verified data (mirrors upsert_company).
        sets, vals = [], []
        for k in ("title", "seniority", "phone", "linkedin_url", "language"):
            v = data.get(k)
            if v:
                sets.append(f"{k}=COALESCE(NULLIF({k},''), ?)")
                vals.append(v)
        # email + email_status move together, and only ever upgrade: set them when
        # the existing email is empty OR the incoming status is strictly better,
        # so a verified email is never downgraded to a guessed one.
        new_email = data.get("email")
        if new_email:
            new_status = data.get("email_status") or "unknown"
            existing_email = (row["email"] or "").strip()
            if (not existing_email
                    or _email_status_rank(new_status) > _email_status_rank(row["email_status"])):
                sets.append("email=?"); vals.append(new_email)
                sets.append("email_status=?"); vals.append(new_status)
        if sets:
            vals.append(row["id"])
            conn.execute(f"UPDATE contacts SET {','.join(sets)} WHERE id=?", vals)
            conn.commit()
        return row["id"]
    cur = conn.execute(
        """INSERT INTO contacts (company_id,name,title,seniority,email,email_status,phone,
           linkedin_url,language,source) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (data["company_id"], data["name"], data.get("title"), data.get("seniority"),
         data.get("email"), data.get("email_status", "unknown"), data.get("phone"),
         data.get("linkedin_url"), data.get("language", "en"), data.get("source")),
    )
    conn.commit()
    return cur.lastrowid


def get_contacts(conn, company_id: int) -> list[dict]:
    rows = conn.execute("SELECT * FROM contacts WHERE company_id=? ORDER BY id", (company_id,)).fetchall()
    return [dict(r) for r in rows]


_HAS_EMAIL_SQL = ("EXISTS (SELECT 1 FROM contacts ct WHERE ct.company_id=c.id "
                  "AND ct.email IS NOT NULL AND TRIM(ct.email) <> '')")


def search_companies(conn, q: str = "", *, industry: str | None = None,
                     geo: str | None = None, has_email: bool | None = None,
                     limit: int = 200) -> list[dict]:
    """Faceted search over your own companies + contacts.

    Each query term (space-split, ANDed) matches the company name/industry/
    description/hq_geo OR any of its contacts' name/title/email. Optional facets:
    ``industry`` and ``geo`` (substring), ``has_email`` (True/False). Results are
    ranked by coverage (companies with emails first) and carry contact_count,
    email_count and the attached contacts list for display.
    """
    where: list[str] = []
    params: list = []
    for term in (q or "").split():
        like = f"%{term.lower()}%"
        where.append(
            "(lower(c.name) LIKE ? OR lower(COALESCE(c.industry,'')) LIKE ? "
            "OR lower(COALESCE(c.description,'')) LIKE ? OR lower(COALESCE(c.hq_geo,'')) LIKE ? "
            "OR EXISTS (SELECT 1 FROM contacts ct WHERE ct.company_id=c.id AND ("
            "lower(COALESCE(ct.name,'')) LIKE ? OR lower(COALESCE(ct.title,'')) LIKE ? "
            "OR lower(COALESCE(ct.email,'')) LIKE ?)))"
        )
        params += [like] * 7
    if industry:
        where.append("lower(COALESCE(c.industry,'')) LIKE ?")
        params.append(f"%{industry.lower()}%")
    if geo:
        where.append("lower(COALESCE(c.hq_geo,'')) LIKE ?")
        params.append(f"%{geo.lower()}%")
    if has_email is True:
        where.append(_HAS_EMAIL_SQL)
    elif has_email is False:
        where.append("NOT " + _HAS_EMAIL_SQL)

    clause = (" WHERE " + " AND ".join(where)) if where else ""
    sql = (
        "SELECT c.id, c.name, c.industry, c.hq_geo, c.size_estimate, c.website, c.domain, "
        "(SELECT COUNT(*) FROM contacts ct WHERE ct.company_id=c.id) AS contact_count, "
        "(SELECT COUNT(*) FROM contacts ct WHERE ct.company_id=c.id AND ct.email IS NOT NULL "
        "AND TRIM(ct.email) <> '') AS email_count "
        "FROM companies c" + clause +
        " ORDER BY email_count DESC, contact_count DESC, c.name COLLATE NOCASE LIMIT ?"
    )
    params.append(max(1, min(limit, 1000)))
    rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if not rows:
        return rows

    # Attach contacts for the matched companies in one query (no N+1).
    ids = [r["id"] for r in rows]
    placeholders = ",".join("?" for _ in ids)
    crows = conn.execute(
        f"SELECT company_id, name, title, seniority, email, email_status, linkedin_url "
        f"FROM contacts WHERE company_id IN ({placeholders}) ORDER BY company_id, id",
        ids,
    ).fetchall()
    by_company: dict[int, list[dict]] = {}
    for cr in crows:
        by_company.setdefault(cr["company_id"], []).append(dict(cr))
    for r in rows:
        r["contacts"] = by_company.get(r["id"], [])
    return rows


# --------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------
def _clamp01(value, default: float = 0.5) -> float:
    """Coerce a strength to a float in [0,1] (a bad value -> default, in-range)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = default
    return max(0.0, min(1.0, v))


def insert_signal(conn, data: dict) -> int | None:
    """Insert a signal, deduped on a natural key. Returns id, or existing id.

    With a URL we dedup on (kind, url). URL-less signals (hiring / job_change /
    news routinely emit them) would otherwise re-insert on every run, so we dedup
    on a NULL-safe natural key (kind + company_id + title + signal_date) instead.
    Genuinely distinct URL-less signals (different title or date) still get their
    own row.
    """
    url = (data.get("url") or "").strip()
    kind = data["kind"]
    if url:
        row = conn.execute("SELECT id FROM signals WHERE kind=? AND url=?", (kind, url)).fetchone()
        if row:
            return row["id"]
    else:
        row = conn.execute(
            """SELECT id FROM signals
               WHERE kind=? AND company_id IS ?
                 AND COALESCE(title,'')=? AND COALESCE(signal_date,'')=?
                 AND url IS NULL""",
            (kind, data.get("company_id"),
             data.get("title") or "", data.get("signal_date") or ""),
        ).fetchone()
        if row:
            return row["id"]
    raw = data.get("raw")
    cur = conn.execute(
        """INSERT INTO signals (company_id,contact_id,kind,title,summary,url,source,
           signal_date,strength,raw) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (data.get("company_id"), data.get("contact_id"), kind, data.get("title"),
         data.get("summary"), url or None, data.get("source"), data.get("signal_date"),
         _clamp01(data.get("strength", 0.5)),
         json.dumps(raw, ensure_ascii=False) if raw is not None else None),
    )
    conn.commit()
    return cur.lastrowid


def count_signals(conn, *, kind: str | None = None, since: str | None = None) -> int:
    q = "SELECT COUNT(*) FROM signals WHERE 1=1"
    params: list = []
    if kind:
        q += " AND kind=?"; params.append(kind)
    if since:
        q += " AND detected_at>=?"; params.append(since)
    return conn.execute(q, params).fetchone()[0]


def get_signals(conn, *, company_id: int | None = None, kind: str | None = None,
                since: str | None = None, limit: int = 200, offset: int = 0) -> list[dict]:
    q = "SELECT * FROM signals WHERE 1=1"
    params: list = []
    if company_id is not None:
        q += " AND company_id=?"; params.append(company_id)
    if kind:
        q += " AND kind=?"; params.append(kind)
    if since:
        q += " AND detected_at>=?"; params.append(since)
    q += " ORDER BY detected_at DESC LIMIT ? OFFSET ?"; params.extend([limit, offset])
    return [dict(r) for r in conn.execute(q, params).fetchall()]


# Fields a post-detection enrichment pass (deep-extraction, company resolution)
# may update on a signal. Anything else is ignored so a caller can never reach
# kind/url/id or inject an arbitrary column.
_SIGNAL_UPDATABLE = {"summary", "signal_date", "title", "url", "contact_id",
                     "company_id", "strength", "deepened_at", "company_resolved_at"}


def update_signal(conn, signal_id: int, **fields) -> None:
    """Update an existing signal's mutable fields (post-detection enrichment)."""
    sets, vals = [], []
    for k, v in fields.items():
        if k in _SIGNAL_UPDATABLE:
            if k == "strength":
                v = _clamp01(v)            # never persist an out-of-range strength
            sets.append(f"{k}=?"); vals.append(v)
    if not sets:
        return
    vals.append(signal_id)
    conn.execute(f"UPDATE signals SET {','.join(sets)} WHERE id=?", vals)
    conn.commit()


def list_undeepened_signals(conn, *, kinds: tuple[str, ...] | list[str],
                            limit: int = 5) -> list[dict]:
    """Highest-value signals not yet deep-extracted, ranked, capped at ``limit``.

    Only signals of the given kinds that carry a fetchable URL, a known company
    (so the fetched article can be re-grounded to that company), and no prior
    deep-extraction attempt (deepened_at IS NULL) are eligible. Ranked by intent
    strength then recency so the cheapest budget buys the most valuable rows.
    """
    if not kinds:
        return []
    placeholders = ",".join("?" for _ in kinds)
    q = (f"SELECT * FROM signals WHERE deepened_at IS NULL "
         f"AND url IS NOT NULL AND url != '' AND company_id IS NOT NULL "
         f"AND kind IN ({placeholders}) "
         f"ORDER BY strength DESC, detected_at DESC LIMIT ?")
    return [dict(r) for r in conn.execute(q, [*kinds, limit]).fetchall()]


# Social signal kinds whose actor company can be resolved (P3.3). They persist
# with company_id NULL (the detector cannot reliably attribute them); resolving
# the author/actor organization turns them into scoreable leads.
SOCIAL_RESOLVABLE_KINDS = ("competitor_engagement", "post_engagement")


def list_unresolved_social_signals(conn, *, limit: int = 20) -> list[dict]:
    """Company-less social signals not yet resolution-attempted, highest intent
    first (competitor_engagement outranks post_engagement), capped at ``limit``.

    A non-empty title/summary is required (resolution needs text to work from).
    """
    placeholders = ",".join("?" for _ in SOCIAL_RESOLVABLE_KINDS)
    q = (f"SELECT * FROM signals WHERE company_id IS NULL "
         f"AND company_resolved_at IS NULL AND kind IN ({placeholders}) "
         f"AND (COALESCE(title,'') != '' OR COALESCE(summary,'') != '') "
         f"ORDER BY strength DESC, detected_at DESC LIMIT ?")
    return [dict(r) for r in conn.execute(q, [*SOCIAL_RESOLVABLE_KINDS, limit]).fetchall()]


# --------------------------------------------------------------------------
# Leads
# --------------------------------------------------------------------------
def upsert_lead(conn, data: dict) -> int:
    key = (data["company_id"], data.get("contact_id"), data.get("icp_id"))
    row = conn.execute(
        "SELECT id FROM leads WHERE company_id=? AND contact_id IS ? AND icp_id IS ?", key
    ).fetchone()
    fields = ("score", "icp_match", "signal_score", "recency_score", "top_signal_id", "reason")
    if row:
        sets = ",".join(f"{f}=?" for f in fields) + ",updated_at=?"
        vals = [data.get(f) for f in fields] + [_now(), row["id"]]
        conn.execute(f"UPDATE leads SET {sets} WHERE id=?", vals)
        conn.commit()
        return row["id"]
    cur = conn.execute(
        """INSERT INTO leads (company_id,contact_id,icp_id,score,icp_match,signal_score,
           recency_score,top_signal_id,reason,status) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (data["company_id"], data.get("contact_id"), data.get("icp_id"),
         data.get("score", 0), data.get("icp_match", 0), data.get("signal_score", 0),
         data.get("recency_score", 0), data.get("top_signal_id"), data.get("reason"),
         data.get("status", "new")),
    )
    conn.commit()
    return cur.lastrowid


def update_lead_status(conn, lead_id: int, status: str, reason: str | None = None) -> None:
    if reason is not None:
        conn.execute("UPDATE leads SET status=?, reason=?, updated_at=? WHERE id=?",
                     (status, reason, _now(), lead_id))
    else:
        conn.execute("UPDATE leads SET status=?, updated_at=? WHERE id=?", (status, _now(), lead_id))
    conn.commit()


def get_lead(conn, lead_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM leads WHERE id=?", (lead_id,)).fetchone()
    return dict(row) if row else None


def get_lead_full(conn, lead_id: int) -> dict | None:
    """One display-ready lead row (same joined shape as list_leads) by id.

    The web lead page + MCP lead_detail use this so opening a lead is an indexed
    point lookup, not a linear scan of a capped list_leads() (which silently
    404s any lead past the cap)."""
    cols = ("SELECT l.*, c.name AS company_name, c.domain, c.industry, c.website, "
            "ct.name AS contact_name, ct.title AS contact_title, ct.email AS contact_email, "
            "ct.email_status AS contact_email_status, ct.linkedin_url AS contact_linkedin, "
            "ct.language AS contact_language, s.kind AS signal_kind, s.title AS signal_title, "
            "s.summary AS signal_summary, s.url AS signal_url, s.signal_date")
    sql = (" FROM leads l JOIN companies c ON c.id=l.company_id "
           "LEFT JOIN contacts ct ON ct.id=l.contact_id "
           "LEFT JOIN signals s ON s.id=l.top_signal_id WHERE l.id=?")
    row = conn.execute(cols + sql, (lead_id,)).fetchone()
    return dict(row) if row else None


# Whitelisted lead sort orders (?sort=) -> safe ORDER BY clause (never user SQL).
_LEAD_SORTS = {
    "score": "l.score DESC",
    "company": "c.name COLLATE NOCASE ASC",
    "recent": "l.updated_at DESC, l.score DESC",
    "status": "l.status ASC, l.score DESC",
}


def _lead_filter_sql(status, icp_id, min_score, q):
    """Shared FROM+WHERE (with joins) for count_leads / list_leads."""
    sql = (" FROM leads l JOIN companies c ON c.id=l.company_id "
           "LEFT JOIN contacts ct ON ct.id=l.contact_id "
           "LEFT JOIN signals s ON s.id=l.top_signal_id WHERE l.score>=?")
    params: list = [min_score]
    if status:
        sql += " AND l.status=?"; params.append(status)
    if icp_id is not None:
        sql += " AND l.icp_id=?"; params.append(icp_id)
    for term in (q or "").split():
        like = f"%{term.lower()}%"
        sql += (" AND (lower(c.name) LIKE ? OR lower(COALESCE(c.industry,'')) LIKE ? "
                "OR lower(COALESCE(ct.name,'')) LIKE ? OR lower(COALESCE(ct.title,'')) LIKE ? "
                "OR lower(COALESCE(ct.email,'')) LIKE ?)")
        params += [like] * 5
    return sql, params


def count_leads(conn, *, status: str | None = None, icp_id: int | None = None,
                min_score: float = 0, q: str = "") -> int:
    sql, params = _lead_filter_sql(status, icp_id, min_score, q)
    return conn.execute("SELECT COUNT(*)" + sql, params).fetchone()[0]


def list_leads(conn, *, status: str | None = None, icp_id: int | None = None,
               min_score: float = 0, q: str = "", sort: str = "score",
               limit: int = 100, offset: int = 0) -> list[dict]:
    """Leads joined with company + contact + top-signal for display.

    ``q`` text-searches company name/industry + contact name/title/email (terms
    ANDed); ``sort`` is one of _LEAD_SORTS (whitelisted, never raw SQL)."""
    cols = ("SELECT l.*, c.name AS company_name, c.domain, c.industry, c.website, "
            "ct.name AS contact_name, ct.title AS contact_title, ct.email AS contact_email, "
            "ct.email_status AS contact_email_status, ct.linkedin_url AS contact_linkedin, "
            "ct.language AS contact_language, s.kind AS signal_kind, s.title AS signal_title, "
            "s.summary AS signal_summary, s.url AS signal_url, s.signal_date")
    sql, params = _lead_filter_sql(status, icp_id, min_score, q)
    order = _LEAD_SORTS.get(sort, _LEAD_SORTS["score"])
    full = cols + sql + f" ORDER BY {order} LIMIT ? OFFSET ?"
    params.extend([limit, offset])
    return [dict(r) for r in conn.execute(full, params).fetchall()]


# --------------------------------------------------------------------------
# Campaigns / messages / replies
# --------------------------------------------------------------------------
def upsert_campaign(conn, name: str, *, icp_id: int | None = None, channel: str = "email",
                    goal: str | None = None, settings: dict | None = None) -> int:
    row = conn.execute("SELECT id FROM campaigns WHERE name=?", (name,)).fetchone()
    if row:
        return row["id"]
    cur = conn.execute(
        "INSERT INTO campaigns (name,icp_id,channel,goal,settings) VALUES (?,?,?,?,?)",
        (name, icp_id, channel, goal, json.dumps(settings or {}, ensure_ascii=False)),
    )
    conn.commit()
    return cur.lastrowid


def list_campaigns(conn) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM campaigns ORDER BY id").fetchall()]


def insert_message(conn, data: dict) -> int:
    cur = conn.execute(
        """INSERT INTO messages (lead_id,campaign_id,signal_id,channel,step,subject,body,
           language,status,variant) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (data["lead_id"], data.get("campaign_id"), data.get("signal_id"),
         data.get("channel", "email"), data.get("step", 1), data.get("subject"),
         data.get("body"), data.get("language", "en"), data.get("status", "draft"),
         data.get("variant")),
    )
    conn.commit()
    return cur.lastrowid


def get_message(conn, message_id: int) -> dict | None:
    row = conn.execute("SELECT * FROM messages WHERE id=?", (message_id,)).fetchone()
    return dict(row) if row else None


def update_message(conn, message_id: int, **fields) -> None:
    if not fields:
        return
    sets = ",".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [message_id]
    conn.execute(f"UPDATE messages SET {sets} WHERE id=?", vals)
    conn.commit()


def list_messages(conn, *, lead_id: int | None = None, status: str | None = None,
                  limit: int = 200) -> list[dict]:
    q = "SELECT * FROM messages WHERE 1=1"
    params: list = []
    if lead_id is not None:
        q += " AND lead_id=?"; params.append(lead_id)
    if status:
        q += " AND status=?"; params.append(status)
    q += " ORDER BY created_at DESC LIMIT ?"; params.append(limit)
    return [dict(r) for r in conn.execute(q, params).fetchall()]


def insert_reply(conn, data: dict) -> int:
    cur = conn.execute(
        """INSERT INTO replies (message_id,lead_id,channel,text,sentiment,draft_reply,draft_status)
           VALUES (?,?,?,?,?,?,?)""",
        (data.get("message_id"), data.get("lead_id"), data.get("channel", "email"),
         data.get("text"), data.get("sentiment"), data.get("draft_reply"),
         data.get("draft_status", "pending")),
    )
    conn.commit()
    return cur.lastrowid


def list_replies(conn, *, draft_status: str | None = None, limit: int = 100) -> list[dict]:
    q = "SELECT * FROM replies WHERE 1=1"
    params: list = []
    if draft_status:
        q += " AND draft_status=?"; params.append(draft_status)
    q += " ORDER BY received_at DESC LIMIT ?"; params.append(limit)
    return [dict(r) for r in conn.execute(q, params).fetchall()]


def update_reply(conn, reply_id: int, **fields) -> None:
    if not fields:
        return
    sets = ",".join(f"{k}=?" for k in fields)
    vals = list(fields.values()) + [reply_id]
    conn.execute(f"UPDATE replies SET {sets} WHERE id=?", vals)
    conn.commit()


# --------------------------------------------------------------------------
# Learnings (campaign optimization) + runs (audit)
# --------------------------------------------------------------------------
def set_learning(conn, key: str, value, *, scope: str = "global",
                 metric: float | None = None, sample_size: int = 0) -> None:
    conn.execute(
        """INSERT INTO learnings (scope,key,value,metric,sample_size,updated_at)
           VALUES (?,?,?,?,?,?)
           ON CONFLICT(scope,key) DO UPDATE SET value=excluded.value, metric=excluded.metric,
                sample_size=excluded.sample_size, updated_at=excluded.updated_at""",
        (scope, key, json.dumps(value, ensure_ascii=False), metric, sample_size, _now()),
    )
    conn.commit()


def get_learning(conn, key: str, scope: str = "global"):
    row = conn.execute("SELECT value,metric,sample_size FROM learnings WHERE scope=? AND key=?",
                       (scope, key)).fetchone()
    if not row:
        return None
    return {"value": json.loads(row["value"]) if row["value"] else None,
            "metric": row["metric"], "sample_size": row["sample_size"]}


def record_run(conn, kind: str, started_at: str, stats: dict) -> int:
    cur = conn.execute(
        "INSERT INTO runs (kind,started_at,finished_at,stats) VALUES (?,?,?,?)",
        (kind, started_at, _now(), json.dumps(stats, ensure_ascii=False)),
    )
    conn.commit()
    return cur.lastrowid


# --------------------------------------------------------------------------
# Jobs (browser-triggered background engine runs)
# --------------------------------------------------------------------------
def create_job(conn, kind: str, *, icp_id: int | None = None,
               params: dict | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO jobs (kind, icp_id, params, status) VALUES (?,?,?, 'queued')",
        (kind, icp_id, json.dumps(params or {}, ensure_ascii=False)),
    )
    conn.commit()
    return cur.lastrowid


def _job_row(row) -> dict | None:
    """Render a jobs row with params/stats JSON-decoded (None when blank)."""
    if not row:
        return None
    d = dict(row)
    for k in ("params", "stats"):
        raw = d.get(k)
        if raw:
            try:
                d[k] = json.loads(raw)
            except (TypeError, ValueError):
                d[k] = None
        else:
            d[k] = None
    return d


def get_job(conn, job_id: int) -> dict | None:
    return _job_row(conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())


def update_job(conn, job_id: int, **fields) -> None:
    """Update arbitrary job columns; params/stats dicts are JSON-encoded."""
    if not fields:
        return
    cols, vals = [], []
    for k, v in fields.items():
        if k in ("params", "stats") and v is not None and not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False)
        cols.append(f"{k}=?")
        vals.append(v)
    vals.append(job_id)
    conn.execute(f"UPDATE jobs SET {','.join(cols)} WHERE id=?", vals)
    conn.commit()


def list_jobs(conn, *, kind: str | None = None, limit: int = 20) -> list[dict]:
    q = "SELECT * FROM jobs"
    p: list = []
    if kind:
        q += " WHERE kind=?"
        p.append(kind)
    q += " ORDER BY id DESC LIMIT ?"
    p.append(limit)
    return [j for j in (_job_row(r) for r in conn.execute(q, p).fetchall()) if j]


def latest_job(conn, kind: str | None = None) -> dict | None:
    q = "SELECT * FROM jobs"
    p: list = []
    if kind:
        q += " WHERE kind=?"
        p.append(kind)
    q += " ORDER BY id DESC LIMIT 1"
    return _job_row(conn.execute(q, p).fetchone())


def running_job(conn, kind: str, icp_id: int | None) -> dict | None:
    """The job actually executing (status='running') for this kind+icp, if any."""
    return _job_row(conn.execute(
        "SELECT * FROM jobs WHERE kind=? AND icp_id IS ? AND status='running' "
        "ORDER BY id DESC LIMIT 1",
        (kind, icp_id),
    ).fetchone())


def active_job(conn, kind: str, icp_id: int | None) -> dict | None:
    """The active (queued OR running) job for this kind+icp (anti-stampede guard).

    A freshly created job sits in 'queued' until its thread flips it to 'running';
    matching both states closes the double-click window where a second submit
    would otherwise see no 'running' job and launch a duplicate.
    """
    return _job_row(conn.execute(
        "SELECT * FROM jobs WHERE kind=? AND icp_id IS ? AND status IN ('queued','running') "
        "ORDER BY id DESC LIMIT 1",
        (kind, icp_id),
    ).fetchone())


def reap_stale_jobs(conn) -> int:
    """Reset jobs stuck in queued/running to 'error' (called once at serve startup).

    A daemon job thread dies with the process on a restart/crash, so its row never
    reaches done/error. Left alone it would (a) permanently block the anti-stampede
    guard for that (kind, icp) and (b) keep the dashboard banner polling forever.
    Returns the number of rows reaped.
    """
    cur = conn.execute(
        "UPDATE jobs SET status='error', "
        "error=COALESCE(NULLIF(error,''), 'interrupted: process restarted'), "
        "finished_at=? WHERE status IN ('queued','running')",
        (_now(),),
    )
    conn.commit()
    return cur.rowcount


# --------------------------------------------------------------------------
# Suppression / do-not-contact
# --------------------------------------------------------------------------
def add_suppression(conn, value: str, *, kind: str = "email",
                    reason: str | None = None) -> None:
    v = (value or "").strip().lower()
    if not v:
        return
    conn.execute(
        "INSERT OR IGNORE INTO suppressions (value, kind, reason) VALUES (?,?,?)",
        (v, kind, reason),
    )
    conn.commit()


def is_suppressed(conn, email: str | None) -> bool:
    """True if this email, its domain, or any parent domain is do-not-contact."""
    e = (email or "").strip().lower()
    if not e:
        return False
    if conn.execute("SELECT 1 FROM suppressions WHERE value=? LIMIT 1", (e,)).fetchone():
        return True
    domain = e.rsplit("@", 1)[-1] if "@" in e else e
    # Walk the domain and its parents so a suppressed acme.com also covers
    # mail.acme.com (a subdomain). Stop at the registrable-ish 2-label suffix.
    labels = [p for p in domain.split(".") if p]
    for i in range(len(labels) - 1):
        suffix = ".".join(labels[i:])
        if conn.execute(
            "SELECT 1 FROM suppressions WHERE value=? AND kind='domain' LIMIT 1",
            (suffix,),
        ).fetchone():
            return True
    return False


def list_suppressions(conn, limit: int = 500) -> list[dict]:
    return [dict(r) for r in conn.execute(
        "SELECT * FROM suppressions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]


def remove_suppression(conn, value: str) -> None:
    conn.execute("DELETE FROM suppressions WHERE value=?",
                 ((value or "").strip().lower(),))
    conn.commit()


def suppress_lead(conn, lead_id: int, *, reason: str | None = None) -> bool:
    """Suppress the lead's contact email, or fall back to the company domain when
    the lead has no contact email (so 'do not contact' is never a silent no-op).
    Returns True if anything was suppressed."""
    row = conn.execute(
        "SELECT ct.email AS email, c.domain AS domain, c.website AS website "
        "FROM leads l "
        "LEFT JOIN contacts ct ON ct.id = l.contact_id "
        "LEFT JOIN companies c ON c.id = l.company_id WHERE l.id=?",
        (lead_id,),
    ).fetchone()
    if not row:
        return False
    email = row["email"]
    if email:
        add_suppression(conn, email, kind="email", reason=reason)
        return True
    # Contact-less lead: suppress the company domain instead.
    domain = (row["domain"] or "").strip().lower()
    if not domain and row["website"]:
        from .enrich import extract_domain
        domain = (extract_domain(row["website"]) or "").lower()
    if domain:
        add_suppression(conn, domain, kind="domain", reason=reason)
        return True
    return False


# --------------------------------------------------------------------------
# Dashboard stats
# --------------------------------------------------------------------------
def stats(conn) -> dict:
    def one(q, *p):
        return conn.execute(q, p).fetchone()[0]
    sent = one("SELECT COUNT(*) FROM messages WHERE status='sent'")
    replied = one("SELECT COUNT(*) FROM messages WHERE replied=1")
    return {
        "companies": one("SELECT COUNT(*) FROM companies"),
        "contacts": one("SELECT COUNT(*) FROM contacts"),
        "signals": one("SELECT COUNT(*) FROM signals"),
        "leads": one("SELECT COUNT(*) FROM leads"),
        "qualified": one("SELECT COUNT(*) FROM leads WHERE status='qualified'"),
        "booked": one("SELECT COUNT(*) FROM leads WHERE status='booked'"),
        "messages_draft": one("SELECT COUNT(*) FROM messages WHERE status='draft'"),
        "messages_sent": sent,
        "replies": one("SELECT COUNT(*) FROM replies"),
        "reply_rate": round(replied / sent, 3) if sent else 0.0,
        "pending_reply_drafts": one("SELECT COUNT(*) FROM replies WHERE draft_status='pending'"),
    }


# Lead lifecycle order for the funnel (disqualified is a drop-out, not a stage).
_LEAD_RANK = {"new": 0, "qualified": 1, "contacted": 2, "replied": 3, "booked": 4}
_FUNNEL_STAGES = [("leads", 0), ("qualified", 1), ("contacted", 2),
                  ("replied", 3), ("booked", 4)]


def lead_funnel(conn, *, icp_id: int | None = None) -> dict:
    """Monotonic pipeline funnel: each stage = leads that reached AT LEAST that
    lifecycle stage. Disqualified leads are excluded but returned separately."""
    sql = "SELECT status, COUNT(*) AS n FROM leads"
    params: list = []
    if icp_id is not None:
        sql += " WHERE icp_id=?"; params.append(icp_id)
    sql += " GROUP BY status"
    counts = {r["status"]: r["n"] for r in conn.execute(sql, params).fetchall()}

    stages = []
    for name, min_rank in _FUNNEL_STAGES:
        reached = sum(c for s, c in counts.items()
                      if _LEAD_RANK.get(s, -1) >= min_rank)
        stages.append({"name": name, "count": reached})
    return {
        "stages": stages,
        "disqualified": counts.get("disqualified", 0),
        "total": stages[0]["count"] if stages else 0,
    }
