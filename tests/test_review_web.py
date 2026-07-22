"""Regression tests for the confirmed web/cli/config/enrich review findings.

All offline: a tmp-file sqlite DB, the Flask test_client, and monkeypatched
DNS / search backends. These guard the security + robustness hardening:
  FIX 1  stored-XSS: scraped/LLM URLs render through safe_url (javascript: -> '#')
  FIX 2  /leads?min_score=abc must not 500
  FIX 3  PrefixMiddleware only claims its own mount point (boundary match)
  FIX 4  lead_status / message_action ignore invalid status/action values
  FIX 5  templates guard a NULL detected_at/received_at slice
  FIX 7  selfcheck probes SearXNG and Google News RSS separately
  FIX 8  config does NOT splat unrelated OpenClaw secrets into os.environ
  FIX 9  verify_email treats a null MX (RFC 7505 "0 .") as 'invalid'
"""

from __future__ import annotations

import sys
import types

import pytest

from prospector import db, icp as icp_mod
from prospector.web import app as web_app
from prospector.web.app import create_app, safe_url


# ---------------------------------------------------------------------------
# Seeding: a lead whose company website + top signal URL are 'javascript:' URIs
# ---------------------------------------------------------------------------

@pytest.fixture
def seeded_xss(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", titles=["CEO"], industries=["real estate"],
                              geos=["Saudi Arabia"])
    icp_id = db.upsert_icp(conn, cfg["name"], cfg)

    cid = db.upsert_company(conn, {
        "name": "Evil Corp",
        "website": "javascript:alert(1)",   # tampered/scraped website
        "industry": "real estate",
        "source": "test",
    })
    sid = db.insert_signal(conn, {
        "company_id": cid,
        "kind": "news",
        "title": "Evil Corp expands",
        "summary": "expansion",
        "url": "javascript:alert(1)",       # tampered/scraped signal url
        "signal_date": "2026-05-30",
        "strength": 0.9,
    })
    lead_id = db.upsert_lead(conn, {
        "company_id": cid, "icp_id": icp_id, "score": 80,
        "top_signal_id": sid, "status": "qualified", "reason": "test",
    })
    # contact with a javascript: linkedin_url renders on the lead page too
    db.upsert_contact(conn, {
        "company_id": cid, "name": "Bad Actor", "title": "CEO",
        "linkedin_url": "javascript:alert(2)", "email_status": "unknown",
    })
    return conn, lead_id, cid, sid


def _client(seeded):
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


# ---------------------------------------------------------------------------
# FIX 1 -- stored XSS: a javascript: href must collapse to '#'
# ---------------------------------------------------------------------------

def test_safe_url_filter_unit():
    assert safe_url("javascript:alert(1)") == "#"
    assert safe_url("JAVAScript:alert(1)") == "#"          # case-insensitive
    assert safe_url("data:text/html;base64,xxx") == "#"
    assert safe_url("  javascript:alert(1)  ") == "#"      # strips first
    assert safe_url("vbscript:msgbox(1)") == "#"
    assert safe_url("") == "#"
    assert safe_url(None) == "#"
    assert safe_url("http://acme.com") == "http://acme.com"
    assert safe_url("https://acme.com/x?y=1") == "https://acme.com/x?y=1"
    assert safe_url("mailto:a@acme.com") == "mailto:a@acme.com"


def test_lead_page_neutralizes_javascript_hrefs(seeded_xss):
    conn, lead_id, cid, sid = seeded_xss
    client = _client(seeded_xss)
    r = client.get(f"/lead/{lead_id}")
    assert r.status_code == 200
    body = r.data.decode()
    # the dangerous scheme is never emitted as a live href
    assert 'href="javascript:alert(1)"' not in body
    assert 'href="javascript:alert(2)"' not in body
    # it is replaced by the neutral '#'
    assert 'href="#"' in body


def test_leads_list_neutralizes_javascript_href(seeded_xss):
    client = _client(seeded_xss)
    r = client.get("/leads")
    assert r.status_code == 200
    assert 'href="javascript:alert(1)"' not in r.data.decode()


def test_signals_feed_neutralizes_javascript_href(seeded_xss):
    client = _client(seeded_xss)
    r = client.get("/signals")
    assert r.status_code == 200
    assert 'href="javascript:alert(1)"' not in r.data.decode()


def test_external_links_have_noopener(monkeypatch, tmp_path):
    # A safe http website still renders, and carries rel=noopener noreferrer.
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", titles=["CEO"], industries=["real estate"])
    icp_id = db.upsert_icp(conn, cfg["name"], cfg)
    cid = db.upsert_company(conn, {"name": "Good Corp", "website": "https://good.example",
                                   "source": "test"})
    lead_id = db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": 70,
                                    "status": "qualified"})
    app = create_app(); app.config.update(TESTING=True)
    body = app.test_client().get(f"/lead/{lead_id}").data.decode()
    assert 'href="https://good.example"' in body
    assert 'rel="noopener noreferrer"' in body


# ---------------------------------------------------------------------------
# FIX 2 -- /leads?min_score=abc must not 500
# ---------------------------------------------------------------------------

def test_leads_junk_min_score_does_not_500(seeded_xss):
    client = _client(seeded_xss)
    assert client.get("/leads?min_score=abc").status_code == 200
    assert client.get("/leads?min_score=").status_code == 200
    assert client.get("/leads?min_score=70").status_code == 200


# ---------------------------------------------------------------------------
# FIX 3 -- PrefixMiddleware only claims paths on a segment boundary
# ---------------------------------------------------------------------------

def test_prefix_middleware_boundary():
    captured = {}

    def downstream(environ, start_response):
        captured["SCRIPT_NAME"] = environ.get("SCRIPT_NAME", "<unset>")
        captured["PATH_INFO"] = environ.get("PATH_INFO")
        return [b"ok"]

    mw = web_app._PrefixMiddleware(downstream, "/prospector")

    # exact prefix -> mounted, PATH_INFO becomes empty
    mw({"PATH_INFO": "/prospector"}, lambda *a: None)
    assert captured["SCRIPT_NAME"] == "/prospector" and captured["PATH_INFO"] == ""

    # under prefix -> stripped on the boundary
    mw({"PATH_INFO": "/prospector/leads"}, lambda *a: None)
    assert captured["SCRIPT_NAME"] == "/prospector" and captured["PATH_INFO"] == "/leads"

    # a path that merely shares the prefix string is NOT claimed (no false strip)
    captured.clear()
    mw({"PATH_INFO": "/prospector/x"}, lambda *a: None)
    assert captured["SCRIPT_NAME"] == "<unset>"
    assert captured["PATH_INFO"] == "/prospector/x"

    # a non-prefixed path passes through untouched
    captured.clear()
    mw({"PATH_INFO": "/healthz"}, lambda *a: None)
    assert captured["SCRIPT_NAME"] == "<unset>"
    assert captured["PATH_INFO"] == "/healthz"


# ---------------------------------------------------------------------------
# FIX 4 -- invalid status/action are ignored (no write)
# ---------------------------------------------------------------------------

def test_lead_status_rejects_invalid_value(seeded_xss):
    conn, lead_id, cid, sid = seeded_xss
    client = _client(seeded_xss)
    r = client.post(f"/lead/{lead_id}/status", data={"status": "pwned"})
    assert r.status_code in (301, 302)
    # status unchanged in the DB (still 'qualified')
    assert db.get_lead(conn, lead_id)["status"] == "qualified"
    # a valid status still applies
    client.post(f"/lead/{lead_id}/status", data={"status": "contacted"})
    assert db.get_lead(conn, lead_id)["status"] == "contacted"


def test_message_action_rejects_invalid_action(seeded_xss):
    conn, lead_id, cid, sid = seeded_xss
    mid = db.insert_message(conn, {"lead_id": lead_id, "channel": "email",
                                   "subject": "Hi", "body": "Hello", "status": "draft"})
    client = _client(seeded_xss)
    r = client.post(f"/message/{mid}/bogus", data={"lead_id": lead_id})
    assert r.status_code in (301, 302)
    # message still a draft (invalid action was ignored)
    assert db.list_messages(conn, lead_id=lead_id)[0]["status"] == "draft"


# ---------------------------------------------------------------------------
# FIX 5 -- NULL detected_at / received_at must not 500 the template
# ---------------------------------------------------------------------------

def test_null_dates_render(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", titles=["CEO"], industries=["real estate"])
    icp_id = db.upsert_icp(conn, cfg["name"], cfg)
    cid = db.upsert_company(conn, {"name": "NullDate Co", "source": "test"})
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "news",
                                  "title": "t", "strength": 0.5})
    # force detected_at NULL (auto-set on insert otherwise)
    conn.execute("UPDATE signals SET detected_at=NULL WHERE id=?", (sid,)); conn.commit()
    lead_id = db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": 60,
                                    "top_signal_id": sid, "status": "qualified"})
    # a reply with NULL received_at
    db.insert_reply(conn, {"lead_id": lead_id, "text": "hi", "draft_reply": "ok",
                           "draft_status": "pending"})
    conn.execute("UPDATE replies SET received_at=NULL"); conn.commit()

    app = create_app(); app.config.update(TESTING=True)
    client = app.test_client()
    assert client.get("/signals").status_code == 200
    assert client.get(f"/lead/{lead_id}").status_code == 200
    assert client.get("/replies").status_code == 200


# ---------------------------------------------------------------------------
# FIX 7 -- selfcheck probes SearXNG and Google News RSS separately
# ---------------------------------------------------------------------------

def test_selfcheck_separates_searxng_and_gnews(monkeypatch, capsys):
    import cli
    from prospector import search

    # SearXNG backend reports DOWN (empty), but the gnews backbone is healthy.
    monkeypatch.setattr(search, "_searxng",
                        lambda q, **k: [], raising=False)
    monkeypatch.setattr(search, "_gnews",
                        lambda q, limit, *a, **k: [{"url": "https://n/x", "title": "t",
                                                    "description": ""}], raising=False)
    monkeypatch.setattr(cli.config, "have_llm", lambda: False)

    rc = cli.cmd_selfcheck(types.SimpleNamespace())
    out = capsys.readouterr().out
    # both backends are reported, on their own lines
    assert "[SearXNG]" in out
    assert "[Google News RSS]" in out
    # the SearXNG-only outage is surfaced (EMPTY), not masked by the merged call
    assert "EMPTY" in out
    # rc is an int (deepseek off => degraded), the function did not crash
    assert isinstance(rc, int)


# ---------------------------------------------------------------------------
# FIX 8 -- config must NOT import unrelated OpenClaw secrets
# ---------------------------------------------------------------------------

def test_config_does_not_splat_unrelated_openclaw_keys(monkeypatch, tmp_path):
    import os
    from prospector import config as config_mod

    fake_openclaw = tmp_path / "openclaw.env"
    fake_openclaw.write_text(
        "DEEPSEEK_API_KEY=sk-deepseek-allowed\n"
        "TELEGRAM_BOT_TOKEN=bot-allowed\n"
        "OPENAI_API_KEY=sk-unrelated-should-not-leak\n"
        "STRIPE_SECRET_KEY=sk-stripe-should-not-leak\n"
    )
    # Clear the keys so setdefault can write (and so a leak is observable).
    for k in ("OPENAI_API_KEY", "STRIPE_SECRET_KEY",
              "DEEPSEEK_API_KEY", "TELEGRAM_BOT_TOKEN"):
        monkeypatch.delenv(k, raising=False)

    # Exercise the real loader with the allow-list the module uses for OpenClaw.
    config_mod._load_env_file(fake_openclaw, only_keys=config_mod._OPENCLAW_ALLOWED_KEYS)

    # Allowed infra keys ARE imported.
    assert os.environ.get("DEEPSEEK_API_KEY") == "sk-deepseek-allowed"
    assert os.environ.get("TELEGRAM_BOT_TOKEN") == "bot-allowed"
    # Unrelated secrets are NOT splatted into the process env.
    assert "OPENAI_API_KEY" not in os.environ
    assert "STRIPE_SECRET_KEY" not in os.environ

    # Sanity: the unrestricted load (project .env path) would import everything,
    # which is exactly why the OpenClaw path must stay allow-listed.
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    config_mod._load_env_file(fake_openclaw)  # no only_keys -> full load
    assert os.environ.get("STRIPE_SECRET_KEY") == "sk-stripe-should-not-leak"


# ---------------------------------------------------------------------------
# FIX 9 -- verify_email treats a null MX (RFC 7505) as 'invalid'
# ---------------------------------------------------------------------------

def _install_fake_dns(monkeypatch, behaviour):
    class _NXDOMAIN(Exception):
        pass

    class _NoAnswer(Exception):
        pass

    mod = types.ModuleType("dns.resolver")
    mod.NXDOMAIN = _NXDOMAIN
    mod.NoAnswer = _NoAnswer
    mod.NoNameservers = _NoAnswer

    def resolve(domain, rtype):
        result = behaviour.get(rtype)
        if isinstance(result, type) and issubclass(result, Exception):
            raise result(f"{rtype}")
        if result is None:
            raise _NoAnswer(rtype)
        return result

    mod.resolve = resolve
    dns_pkg = types.ModuleType("dns")
    dns_pkg.resolver = mod
    monkeypatch.setitem(sys.modules, "dns", dns_pkg)
    monkeypatch.setitem(sys.modules, "dns.resolver", mod)


def test_verify_email_null_mx_is_invalid(monkeypatch):
    from prospector import enrich
    # RFC 7505 null MX: a single "0 ." record -> domain refuses mail.
    _install_fake_dns(monkeypatch, {"MX": ["0 ."]})
    assert enrich.verify_email("sara@nomail.example") == "invalid"


def test_verify_email_real_mx_still_verified(monkeypatch):
    from prospector import enrich
    _install_fake_dns(monkeypatch, {"MX": ["10 mail.acme.com."]})
    assert enrich.verify_email("sara@acme.com") == "verified"


def test_is_null_mx_helper():
    from prospector import enrich
    assert enrich._is_null_mx(["0 ."]) is True
    assert enrich._is_null_mx(["."]) is True
    assert enrich._is_null_mx(["10 mail.acme.com."]) is False
    assert enrich._is_null_mx([]) is False
    # mixed: a real MX alongside a null one is NOT a pure null-MX set
    assert enrich._is_null_mx(["0 .", "10 mail.acme.com."]) is False
