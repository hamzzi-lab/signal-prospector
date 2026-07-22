"""Action feedback + non-silent failures (P0.3).

Today a POST redirects with no confirmation and the /draft route swallows every
exception (`except Exception: pass`), so a missing DeepSeek key looks exactly
like success. These tests pin: a SECRET_KEY is set (flash needs it), every action
flashes a result, and a draft failure surfaces an error instead of a silent OK.
"""

from __future__ import annotations

import pytest

from prospector import db, icp as icp_mod
from prospector.web.app import create_app


@pytest.fixture
def seeded(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    conn = db.init_db(dbpath)
    cfg = icp_mod.default_icp("KSA RE", titles=["CEO"], industries=["real estate"])
    icp_id = db.upsert_icp(conn, cfg["name"], cfg)
    cid = db.upsert_company(conn, {"name": "Acme", "source": "test"})
    sid = db.insert_signal(conn, {"company_id": cid, "kind": "funding",
                                  "title": "Acme raises", "strength": 0.9})
    lead_id = db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": 80,
                                    "top_signal_id": sid, "status": "qualified"})
    return conn, icp_id, lead_id


def _client():
    app = create_app()
    app.config.update(TESTING=True)
    return app.test_client()


def test_secret_key_is_set():
    assert create_app().secret_key            # flash() would 500 without this


def test_secret_key_file_is_owner_only(monkeypatch, tmp_path):
    """A persisted session secret must not be group/world readable (0o600)."""
    import stat

    from prospector import config as config_mod
    monkeypatch.setattr(config_mod, "DATA_DIR", tmp_path)
    monkeypatch.delenv("PROSPECTOR_SECRET_KEY", raising=False)
    key_file = tmp_path / ".secret_key"
    if key_file.exists():
        key_file.unlink()
    key = config_mod._secret_key()
    assert key and len(key) >= 32
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600


def test_icp_create_flashes_success(seeded):
    body = _client().post("/icps", data={"name": "New ICP", "industries": "saas"},
                          follow_redirects=True).data.decode().lower()
    assert "flash" in body
    assert "creat" in body                    # "created"


def test_draft_failure_is_surfaced_not_swallowed(seeded, monkeypatch):
    conn, icp_id, lead_id = seeded

    def boom(*a, **k):
        raise RuntimeError("deepseek down")

    monkeypatch.setattr("prospector.outreach.draft_for_lead", boom)
    r = _client().post(f"/lead/{lead_id}/draft", data={"channel": "email"},
                       follow_redirects=True)
    assert r.status_code == 200               # no 500: failure is handled
    body = r.data.decode().lower()
    assert "flash-error" in body or "could not" in body or "failed" in body


def test_draft_success_flashes(seeded, monkeypatch):
    monkeypatch.setattr("prospector.outreach.draft_for_lead", lambda *a, **k: 123)
    conn, icp_id, lead_id = seeded
    body = _client().post(f"/lead/{lead_id}/draft", data={"channel": "email"},
                          follow_redirects=True).data.decode().lower()
    assert "draft" in body and "flash" in body


def test_delete_blocked_flashes_error(seeded):
    conn, icp_id, lead_id = seeded            # this ICP has a lead -> delete blocked
    body = _client().post(f"/icp/{icp_id}/delete",
                          follow_redirects=True).data.decode().lower()
    assert db.get_icp(conn, icp_id) is not None
    assert "flash-error" in body or "lead" in body
