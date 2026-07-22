"""Offline tests for prospector.notify (Telegram notifications).

No live network. We monkeypatch ``httpx.post`` (the transport the notify
module uses) to capture outbound calls and simulate 200 / non-200 responses.
The DB is an in-memory sqlite seeded with a company, contact, signal and a
hot lead so notify_hot_leads has real rows to format.
"""

from __future__ import annotations

import httpx
import pytest

from prospector import config, db, notify


# --- fake httpx response + capturing post -----------------------------------
class _FakeResp:
    def __init__(self, status_code=200):
        self.status_code = status_code


@pytest.fixture
def capture_post(monkeypatch):
    """Replace httpx.post with a capturing stub returning 200 by default."""
    calls = []

    def _fake_post(url, *, json=None, data=None, files=None, timeout=None):
        calls.append({"url": url, "json": json, "data": data, "files": files})
        return _FakeResp(200)

    # ensure a token/user id are present so _configured() passes
    monkeypatch.setattr(config, "TELEGRAM_TOKEN", "TESTTOKEN", raising=False)
    monkeypatch.setattr(config, "TELEGRAM_USER_ID", "123456789", raising=False)
    monkeypatch.setattr(httpx, "post", _fake_post)
    return calls


# --- send() -----------------------------------------------------------------
def test_send_returns_true_on_200(capture_post):
    assert notify.send("hello") is True
    assert len(capture_post) == 1
    payload = capture_post[0]["json"]
    assert payload["text"] == "hello"
    assert payload["chat_id"] == "123456789"
    assert payload["parse_mode"] == "HTML"
    assert "api.telegram.org/botTESTTOKEN/sendMessage" in capture_post[0]["url"]


def test_send_chunks_long_text(capture_post):
    # 9500 chars -> 3 chunks at 4000 boundary (4000 + 4000 + 1500)
    long_text = "x" * 9500
    assert notify.send(long_text) is True
    assert len(capture_post) == 3
    lengths = [len(c["json"]["text"]) for c in capture_post]
    assert lengths == [4000, 4000, 1500]
    # reassembled text is identical (no data lost in chunking)
    assert "".join(c["json"]["text"] for c in capture_post) == long_text


def test_send_returns_false_when_token_missing(monkeypatch):
    calls = []

    def _fake_post(*a, **k):
        calls.append((a, k))
        return _FakeResp(200)

    monkeypatch.setattr(httpx, "post", _fake_post)
    monkeypatch.setattr(config, "TELEGRAM_TOKEN", "", raising=False)
    monkeypatch.setattr(config, "TELEGRAM_USER_ID", "123456789", raising=False)

    assert notify.send("hello") is False
    # no network attempted when unconfigured
    assert calls == []


def test_send_returns_false_on_non_200(capture_post, monkeypatch):
    def _fail_post(url, *, json=None, data=None, files=None, timeout=None):
        return _FakeResp(500)

    monkeypatch.setattr(httpx, "post", _fail_post)
    assert notify.send("hello") is False


def test_send_returns_false_on_exception(capture_post, monkeypatch):
    def _boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", _boom)
    # must not raise, just return False
    assert notify.send("hello") is False


# --- send_document ----------------------------------------------------------
def test_send_document_multipart(capture_post):
    ok = notify.send_document("report.tsv", b"a\tb\n1\t2\n", caption="export")
    assert ok is True
    call = capture_post[-1]
    assert "sendDocument" in call["url"]
    assert call["data"]["caption"] == "export"
    assert call["data"]["chat_id"] == "123456789"
    assert "document" in call["files"]


def test_send_document_false_when_unconfigured(monkeypatch):
    monkeypatch.setattr(config, "TELEGRAM_TOKEN", "", raising=False)
    assert notify.send_document("f.txt", b"data") is False


def test_send_document_never_raises(capture_post, monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(httpx, "post", _boom)
    assert notify.send_document("f.txt", b"data") is False


# --- notify_hot_leads -------------------------------------------------------
def _seed_hot_lead(conn):
    cid = db.upsert_company(conn, {
        "name": "Acme Robotics",
        "domain": "acme.example",
        "industry": "Manufacturing",
        "source": "test",
    })
    contact_id = db.upsert_contact(conn, {
        "company_id": cid,
        "name": "Sara Al Fulan",
        "title": "VP Engineering",
        "seniority": "vp",
        "email": "sara@acme.example",
    })
    icp_id = db.upsert_icp(conn, "test_icp", {"titles": ["VP Engineering"]})
    sig_id = db.insert_signal(conn, {
        "company_id": cid,
        "kind": "funding",
        "title": "Acme raises 12M to 15M Series A",
        "summary": "Series A round closed.",
        "url": "https://news.example.com/acme-funding",
        "source": "test",
        "strength": 0.9,
    })
    db.upsert_lead(conn, {
        "company_id": cid,
        "contact_id": contact_id,
        "icp_id": icp_id,
        "score": 88,
        "signal_score": 0.9,
        "icp_match": 0.9,
        "recency_score": 1.0,
        "top_signal_id": sig_id,
        "reason": "strong funding signal",
    })
    return cid


def test_notify_hot_leads_formats_digest(capture_post):
    conn = db.init_db(":memory:")
    _seed_hot_lead(conn)

    n, ok = notify.notify_hot_leads(conn, min_score=70, limit=10)
    assert n == 1
    assert ok is True
    assert len(capture_post) == 1

    text = capture_post[0]["json"]["text"]
    # digest content
    assert "Acme Robotics" in text
    assert "88" in text                      # score
    assert "funding" in text                 # signal_kind
    assert "Series A" in text                # signal_title
    assert "Sara Al Fulan" in text           # contact
    assert "VP Engineering" in text          # contact title

    # CRITICAL: no em-dash or en-dash in client-facing message
    assert "—" not in text              # em-dash
    assert "–" not in text              # en-dash


def test_digest_strips_dashes_from_upstream_data():
    # even if signal/company data carries em/en-dashes, our digest must not
    leads = [{
        "company_name": "Acme — Robotics",
        "score": 90,
        "signal_kind": "funding",
        "signal_title": "raises 12M – 15M Series A",
        "contact_name": "Sara",
        "contact_title": "VP — Eng",
    }]
    text = notify._format_digest(leads)
    assert "—" not in text
    assert "–" not in text
    # the data is preserved, just dash-normalized
    assert "Acme" in text and "Robotics" in text
    assert "12M to 15M" in text


def test_notify_hot_leads_empty_returns_zero(capture_post):
    conn = db.init_db(":memory:")
    n, ok = notify.notify_hot_leads(conn, min_score=70, limit=10)
    assert n == 0
    assert ok is True            # nothing to send is not a delivery failure
    # nothing sent when no qualifying leads
    assert capture_post == []


def test_notify_hot_leads_reports_delivery_failure(capture_post, monkeypatch):
    """When the Telegram send fails (bad/expired token), the count is reported
    with ok=False so the CLI never claims a delivery that did not happen."""
    conn = db.init_db(":memory:")
    _seed_hot_lead(conn)
    monkeypatch.setattr(notify, "send", lambda *a, **k: False)
    n, ok = notify.notify_hot_leads(conn, min_score=70, limit=10)
    assert n == 1
    assert ok is False


def test_notify_hot_leads_respects_min_score(capture_post):
    conn = db.init_db(":memory:")
    cid = db.upsert_company(conn, {"name": "LowCo", "domain": "low.example", "source": "t"})
    db.upsert_lead(conn, {"company_id": cid, "score": 40})
    # min_score above the only lead -> nothing
    n, ok = notify.notify_hot_leads(conn, min_score=70, limit=10)
    assert n == 0
    assert ok is True
    assert capture_post == []
