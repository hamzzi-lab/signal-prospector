"""Self-serve ICP management (P0.2).

Defining the ideal buyer is step one of the product, yet today it needs a 9-flag
shell command. These tests pin browser-based ICP CRUD:

  DB layer:  update_icp (by id, supports rename), set_icp_active, delete_icp
             (refuses while leads reference it, to preserve history).
  Web layer: /icps lists + create form; POST /icps creates from comma fields;
             /icp/<id>/edit renders prefilled + POST updates; activate toggles;
             delete removes (or is blocked when leads exist).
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


def _seed_icp(conn, name="KSA RE"):
    cfg = icp_mod.default_icp(name, titles=["CEO"], industries=["real estate"],
                              geos=["Saudi Arabia"])
    return db.upsert_icp(conn, name, cfg)


# ---------------------------------------------------------------------------
# DB layer
# ---------------------------------------------------------------------------

def test_update_icp_changes_config_and_name(conn):
    icp_id = _seed_icp(conn)
    new_cfg = icp_mod.default_icp("KSA Proptech", industries=["proptech"])
    assert db.update_icp(conn, icp_id, name="KSA Proptech", cfg=new_cfg) is True
    rec = db.get_icp(conn, icp_id)
    assert rec["name"] == "KSA Proptech"
    assert rec["config"]["industries"] == ["proptech"]


def test_set_icp_active_toggles(conn):
    icp_id = _seed_icp(conn)
    db.set_icp_active(conn, icp_id, False)
    assert db.get_icp(conn, icp_id)["active"] == 0
    db.set_icp_active(conn, icp_id, True)
    assert db.get_icp(conn, icp_id)["active"] == 1


def test_delete_icp_when_empty(conn):
    icp_id = _seed_icp(conn)
    assert db.delete_icp(conn, icp_id) is True
    assert db.get_icp(conn, icp_id) is None


def test_delete_icp_blocked_when_leads_exist(conn):
    icp_id = _seed_icp(conn)
    cid = db.upsert_company(conn, {"name": "Acme", "source": "test"})
    db.upsert_lead(conn, {"company_id": cid, "icp_id": icp_id, "score": 50})
    assert db.delete_icp(conn, icp_id) is False        # history preserved
    assert db.get_icp(conn, icp_id) is not None


# ---------------------------------------------------------------------------
# Web layer
# ---------------------------------------------------------------------------

def test_icps_page_lists_and_has_create_form(conn):
    _seed_icp(conn)
    body = _client().get("/icps").data.decode()
    assert "KSA RE" in body
    assert 'action="/icps"' in body          # the create form posts here
    assert "industries" in body              # field present


def test_create_icp_from_form(conn):
    r = _client().post("/icps", data={
        "name": "SaaS founders",
        "titles": "CEO, CTO",
        "industries": "saas, software",
        "geos": "United States",
        "keywords": "outbound, prospecting",
        "exclude_keywords": "student",
        "competitors": "Apollo",
        "sizes": "11-50",
        "languages": "en",
        "seed_companies": "",
    })
    assert r.status_code in (301, 302)
    rec = db.get_icp_by_name(conn, "SaaS founders")
    assert rec is not None
    assert rec["config"]["titles"] == ["CEO", "CTO"]
    assert rec["config"]["industries"] == ["saas", "software"]
    assert rec["config"]["competitors"] == ["Apollo"]


def test_create_icp_requires_name(conn):
    before = len(db.list_icps(conn))
    r = _client().post("/icps", data={"name": "", "industries": "x"})
    assert r.status_code in (301, 302, 400)
    assert len(db.list_icps(conn)) == before     # nothing created


def test_edit_page_renders_prefilled(conn):
    icp_id = _seed_icp(conn)
    body = _client().get(f"/icp/{icp_id}/edit").data.decode()
    assert body.count("CEO") >= 1               # titles prefilled
    assert "real estate" in body                # industries prefilled


def test_edit_icp_updates_config(conn):
    icp_id = _seed_icp(conn)
    r = _client().post(f"/icp/{icp_id}/edit", data={
        "name": "KSA RE",
        "titles": "CEO, Managing Director",
        "industries": "real estate, proptech",
        "geos": "Saudi Arabia, UAE",
        "keywords": "", "exclude_keywords": "", "competitors": "ROSHN",
        "sizes": "", "languages": "en, ar", "seed_companies": "",
    })
    assert r.status_code in (301, 302)
    cfg = db.get_icp(conn, icp_id)["config"]
    assert cfg["industries"] == ["real estate", "proptech"]
    assert cfg["competitors"] == ["ROSHN"]
    assert cfg["languages"] == ["en", "ar"]


def test_activate_toggle_route(conn):
    icp_id = _seed_icp(conn)
    assert db.get_icp(conn, icp_id)["active"] == 1
    _client().post(f"/icp/{icp_id}/activate")
    assert db.get_icp(conn, icp_id)["active"] == 0
    _client().post(f"/icp/{icp_id}/activate")
    assert db.get_icp(conn, icp_id)["active"] == 1


def test_delete_icp_route(conn):
    icp_id = _seed_icp(conn)
    r = _client().post(f"/icp/{icp_id}/delete")
    assert r.status_code in (301, 302)
    assert db.get_icp(conn, icp_id) is None
