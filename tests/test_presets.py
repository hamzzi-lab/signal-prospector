"""ICP presets + quickstart wiring (P1.5)."""

from __future__ import annotations

import types

import pytest

from prospector import db, presets


@pytest.fixture
def conn(monkeypatch, tmp_path):
    dbpath = str(tmp_path / "prospector.db")
    monkeypatch.setattr(db.config, "DB_PATH", dbpath)
    return db.init_db(dbpath)


def test_list_presets_nonempty():
    items = presets.list_presets()
    assert len(items) >= 3
    for it in items:
        assert it["slug"] and it["name"]


def test_get_preset_returns_full_cfg():
    cfg = presets.get_preset("ksa-real-estate")
    assert cfg["name"] == "KSA real estate developers"
    assert "real estate" in cfg["industries"]
    # full ICP shape (all nine list fields present)
    for f in ("titles", "industries", "geos", "keywords", "exclude_keywords",
              "competitors", "sizes", "languages", "seed_companies"):
        assert f in cfg


def test_get_preset_name_override():
    cfg = presets.get_preset("saas-founders", name="My SaaS ICP")
    assert cfg["name"] == "My SaaS ICP"
    assert "saas" in cfg["industries"]


def test_get_preset_unknown_is_none():
    assert presets.get_preset("does-not-exist") is None


def test_cli_init_icp_from_preset(conn):
    import cli
    cli.cmd_init_icp(types.SimpleNamespace(
        name="My RE", preset="ksa-real-estate",
        titles="", industries="", geos="", keywords="", exclude="",
        competitors="", sizes="", languages="", seed=""))
    rec = db.get_icp_by_name(conn, "My RE")
    assert rec is not None
    assert "real estate" in rec["config"]["industries"]


def test_cli_init_icp_explicit_flags_override_preset(conn):
    import cli
    cli.cmd_init_icp(types.SimpleNamespace(
        name="My RE2", preset="ksa-real-estate",
        titles="", industries="fintech", geos="", keywords="", exclude="",
        competitors="", sizes="", languages="", seed=""))
    rec = db.get_icp_by_name(conn, "My RE2")
    # explicit --industries overrides the preset's industries
    assert rec["config"]["industries"] == ["fintech"]
