"""Website-to-ICP onboarding (P1.3) - the signature onboarding hook.

Paste a URL -> scrape free-first -> DeepSeek infers the ICP fields -> prefill the
create form. These tests pin the draft builder + the /onboard route.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod
from prospector.web.app import create_app


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


# --- draft builder ---------------------------------------------------------

def test_normalize_url_adds_scheme_and_rejects_junk():
    from prospector import onboard
    assert onboard._normalize_url("acme.com") == "https://acme.com"
    assert onboard._normalize_url("https://acme.com/x") == "https://acme.com/x"
    assert onboard._normalize_url("not a url") is None
    assert onboard._normalize_url("") is None


def test_draft_icp_from_url_uses_llm(monkeypatch):
    from prospector import config, llm, onboard
    monkeypatch.setattr(config, "have_llm", lambda: True)
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {
        "name": "RE brokers KSA",
        "industries": ["real estate"], "titles": ["Broker", "Managing Director"],
        "geos": ["Saudi Arabia"], "keywords": ["off-plan"], "languages": ["en"],
    })
    out = onboard.draft_icp_from_url(
        "example.com", fetch_fn=lambda u: "We build communities and sell homes in KSA.")
    assert "error" not in out
    cfg = out["config"]
    assert cfg["industries"] == ["real estate"]
    assert "Broker" in cfg["titles"]
    assert cfg["geos"] == ["Saudi Arabia"]
    assert out["name"] == "RE brokers KSA"
    assert out["source_url"] == "https://example.com"


def test_draft_icp_from_url_no_llm_falls_back_to_domain(monkeypatch):
    from prospector import config, onboard
    monkeypatch.setattr(config, "have_llm", lambda: False)
    out = onboard.draft_icp_from_url("https://acme.com",
                                     fetch_fn=lambda u: "some site text")
    assert "error" not in out
    # never fabricates: empty fields, name derived from the domain
    assert out["name"] == "acme.com"
    assert out["config"]["industries"] == []


def test_draft_icp_from_url_bad_url():
    from prospector import onboard
    out = onboard.draft_icp_from_url("nonsense", fetch_fn=lambda u: "x")
    assert out.get("error")


def test_draft_icp_from_url_unfetchable_is_soft(monkeypatch):
    from prospector import config, onboard
    monkeypatch.setattr(config, "have_llm", lambda: True)
    out = onboard.draft_icp_from_url("https://acme.com",
                                     fetch_fn=lambda u: "")   # nothing scraped
    assert out.get("error")                                   # surfaced, not fabricated


# --- web route -------------------------------------------------------------

def test_icps_page_has_onboard_box(conn):
    body = _client().get("/icps").data.decode()
    assert 'action="/onboard"' in body
    assert 'name="url"' in body


def test_onboard_route_prefills_create_form(conn, monkeypatch):
    monkeypatch.setattr("prospector.onboard.draft_icp_from_url", lambda url, **k: {
        "name": "Drafted ICP", "source_url": "https://x.com",
        "config": icp_mod.default_icp("Drafted ICP", industries=["proptech"],
                                      titles=["CEO"]),
    })
    body = _client().post("/onboard", data={"url": "x.com"},
                          follow_redirects=True).data.decode()
    assert "proptech" in body            # industries prefilled into the form
    assert "Drafted ICP" in body         # name prefilled
    assert "flash" in body.lower()


def test_onboard_invalid_url_flashes_error(conn, monkeypatch):
    monkeypatch.setattr("prospector.onboard.draft_icp_from_url",
                        lambda url, **k: {"error": "invalid url"})
    body = _client().post("/onboard", data={"url": "junk"},
                          follow_redirects=True).data.decode().lower()
    assert "flash-error" in body or "could not" in body


# --- P1.4 no-code ICP from a free-text description -------------------------

def test_draft_icp_from_text_uses_llm(monkeypatch):
    from prospector import config, llm, onboard
    monkeypatch.setattr(config, "have_llm", lambda: True)
    monkeypatch.setattr(llm, "json_complete", lambda *a, **k: {
        "name": "SaaS for brokers", "industries": ["real estate"],
        "titles": ["Broker"], "languages": ["en"]})
    out = onboard.draft_icp_from_text("I sell a CRM to real estate brokers in KSA")
    assert "error" not in out
    assert out["config"]["industries"] == ["real estate"]
    assert out["name"] == "SaaS for brokers"


def test_draft_icp_from_text_too_short():
    from prospector import onboard
    assert onboard.draft_icp_from_text("x").get("error")


def test_onboard_route_accepts_description(conn, monkeypatch):
    monkeypatch.setattr("prospector.onboard.draft_icp_from_text", lambda desc, **k: {
        "name": "Desc ICP", "config": icp_mod.default_icp("Desc ICP",
                                                          industries=["fintech"])})
    body = _client().post("/onboard", data={"url": "", "description": "we sell to banks"},
                          follow_redirects=True).data.decode()
    assert "fintech" in body and "Desc ICP" in body


def test_onboard_route_needs_url_or_description(conn):
    body = _client().post("/onboard", data={"url": "", "description": ""},
                          follow_redirects=True).data.decode().lower()
    assert "flash-error" in body or "paste" in body or "describe" in body


# --- SSRF defense (security review) ----------------------------------------

def test_is_safe_url_rejects_internal_and_bad_schemes():
    from prospector import onboard
    assert onboard._is_safe_url("http://127.0.0.1/x") is False
    assert onboard._is_safe_url("http://169.254.169.254/latest/meta-data/") is False
    assert onboard._is_safe_url("http://10.1.2.3") is False
    assert onboard._is_safe_url("http://192.168.0.1") is False
    assert onboard._is_safe_url("http://[::1]/") is False
    assert onboard._is_safe_url("ftp://8.8.8.8/") is False        # non-http scheme
    assert onboard._is_safe_url("file:///etc/passwd") is False
    assert onboard._is_safe_url("http://8.8.8.8/") is True        # public IP literal


def test_safe_fetch_blocks_internal_without_network():
    from prospector import onboard
    # loopback/link-local are rejected before any socket connect (no network)
    assert onboard._safe_fetch("http://127.0.0.1:8888/") is None
    assert onboard._safe_fetch("http://169.254.169.254/") is None


def test_draft_from_internal_url_is_refused():
    from prospector import onboard
    # default (safe) fetch path must not reach an internal address
    out = onboard.draft_icp_from_url("http://127.0.0.1:8888")
    assert out.get("error")
