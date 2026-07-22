"""Regression tests for confirmed review findings in prospector/export.py + notify.py.

FIX 1: the FULL banned-dash set must be folded out of client-facing text, not
       just em (U+2014) and en (U+2013) dashes. The remaining offenders are the
       figure-dash (U+2012), the horizontal-bar (U+2015) and the minus-sign
       (U+2212). They must never reach a CSV/XLSX cell nor a Telegram digest.
FIX 2: the Telegram digest must chunk on LINE boundaries (packing whole lines up
       to ~4000 chars) so a balanced ``<b>..</b>`` line authored by the digest is
       never cut across a 4000-char slice, which would corrupt the HTML message
       and silently drop leads. Every emitted chunk must carry balanced <b> tags.
"""

from __future__ import annotations

import csv

import openpyxl
import pytest

from prospector import config, db, export, notify

# The three banned characters NOT covered before this fix.
FIGURE_DASH = "‒"
HORIZONTAL_BAR = "―"
MINUS_SIGN = "−"
# Also re-assert em/en for completeness.
EM_DASH = "—"
EN_DASH = "–"

# Every character in the banned set the codebase must strip.
ALL_BANNED = [EM_DASH, EN_DASH, FIGURE_DASH, HORIZONTAL_BAR, MINUS_SIGN]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def conn():
    c = db.init_db(":memory:")
    yield c
    c.close()


@pytest.fixture(autouse=True)
def no_crm_tokens(monkeypatch):
    monkeypatch.setattr(config, "HUBSPOT_TOKEN", "", raising=False)
    monkeypatch.setattr(config, "PIPEDRIVE_TOKEN", "", raising=False)
    monkeypatch.setattr(config, "PIPEDRIVE_DOMAIN", "", raising=False)


def _assert_clean(text: str):
    for ch in ALL_BANNED:
        assert ch not in text, f"banned char {hex(ord(ch))} leaked into {text!r}"


# ---------------------------------------------------------------------------
# FIX 1 - export._clean strips the full banned set
# ---------------------------------------------------------------------------
def test_export_clean_strips_all_banned_dashes():
    raw = f"a{FIGURE_DASH}b{HORIZONTAL_BAR}c{MINUS_SIGN}d{EM_DASH}e{EN_DASH}f"
    out = export._clean(raw)
    _assert_clean(out)
    # every banned char folded to a plain ascii hyphen
    assert out == "a-b-c-d-e-f"


def test_export_clean_leaves_ascii_hyphen_untouched():
    # a normal compound hyphen must survive
    assert export._clean("co-founder") == "co-founder"


def _seed_one_lead(conn, reason):
    icp_id = db.upsert_icp(conn, "Test ICP", {"titles": ["CTO"]})
    cid = db.upsert_company(conn, {
        "name": "Acme Robotics", "domain": "acme.example",
        "industry": "Manufacturing", "source": "test",
    })
    ctid = db.upsert_contact(conn, {
        "company_id": cid, "name": "Dana Lee", "title": "CTO",
        "email": "dana@acme.example", "source": "test",
    })
    sig = db.insert_signal(conn, {
        "company_id": cid, "kind": "funding", "title": "Acme raises Series B",
        "url": "https://news.example/acme", "source": "test", "strength": 0.9,
    })
    db.upsert_lead(conn, {
        "company_id": cid, "contact_id": ctid, "icp_id": icp_id,
        "score": 87.5, "top_signal_id": sig, "reason": reason,
    })
    return cid


def test_export_csv_strips_figure_bar_minus(conn, tmp_path):
    # reason carries figure-dash, horizontal-bar and minus-sign
    reason = f"Strong fit{FIGURE_DASH}recent funding{HORIZONTAL_BAR}act now{MINUS_SIGN}fast"
    _seed_one_lead(conn, reason)
    out = tmp_path / "leads.csv"
    n = export.export_csv(conn, str(out))
    assert n == 1
    raw = out.read_text(encoding="utf-8")
    _assert_clean(raw)
    # value preserved, just hyphenated
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert rows[0]["reason"] == "Strong fit-recent funding-act now-fast"


def test_export_xlsx_strips_figure_bar_minus(conn, tmp_path):
    reason = f"raises 12M{MINUS_SIGN}15M{HORIZONTAL_BAR}{FIGURE_DASH}now"
    _seed_one_lead(conn, reason)
    out = tmp_path / "leads.xlsx"
    export.export_xlsx(conn, str(out))
    wb = openpyxl.load_workbook(out)
    ws = wb["Leads"]
    for row in ws.iter_rows(min_row=2, values_only=True):
        for v in row:
            _assert_clean(str(v))


# ---------------------------------------------------------------------------
# FIX 1 - notify._no_dashes strips the full banned set
# ---------------------------------------------------------------------------
def test_notify_no_dashes_strips_figure_bar_minus():
    for ch in (FIGURE_DASH, HORIZONTAL_BAR, MINUS_SIGN):
        assert notify._no_dashes(f"a{ch}b") == "a-b", hex(ord(ch))


def test_notify_digest_strips_figure_bar_minus():
    leads = [{
        "company_name": f"Acme{FIGURE_DASH}Robotics",
        "score": 90,
        "signal_kind": "funding",
        "signal_title": f"raises 12M{MINUS_SIGN}15M Series A",
        "contact_name": "Sara",
        "contact_title": f"VP{HORIZONTAL_BAR}Eng",
    }]
    text = notify._format_digest(leads)
    _assert_clean(text)
    # data preserved
    assert "Acme" in text and "Robotics" in text
    assert "12M-15M" in text
    assert "VP-Eng" in text


# ---------------------------------------------------------------------------
# FIX 2 - line-boundary chunking keeps every chunk's <b> tags balanced
# ---------------------------------------------------------------------------
def _big_digest(n=400):
    leads = []
    for i in range(n):
        leads.append({
            "company_name": f"Company {i}",
            "score": 80 + (i % 10),
            "signal_kind": "funding",
            "signal_title": f"raises {i}M to {i + 3}M Series A",
            "contact_name": f"Person {i}",
            "contact_title": "VP Engineering",
        })
    return notify._format_digest(leads)


def test_chunk_packs_whole_lines_balanced_tags():
    digest = _big_digest(400)
    # must actually exceed one Telegram chunk to exercise the splitter
    assert len(digest) > notify._CHUNK
    chunks = notify._chunk(digest)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c) <= notify._CHUNK
        # every chunk independently tag-balanced: no <b> cut from its </b>
        assert c.count("<b>") == c.count("</b>")
    # no whole line was lost: rejoining yields the original digest
    assert "\n".join(chunks) == digest


def test_chunk_single_oversized_line_falls_back_to_raw_slice():
    # a non-digest blob with no newlines must still split (and reassemble) so the
    # legacy raw-slice behaviour is preserved for that case.
    blob = "x" * 9500
    chunks = notify._chunk(blob)
    assert [len(c) for c in chunks] == [4000, 4000, 1500]
    assert "".join(chunks) == blob


def test_chunk_empty_text_is_single_empty_chunk():
    assert notify._chunk("") == [""]


def test_send_chunks_on_line_boundaries(monkeypatch):
    """End-to-end: send() of a multi-lead digest issues one balanced call per chunk."""
    sent = []

    class _Resp:
        status_code = 200

    def _fake_post(url, *, json=None, data=None, files=None, timeout=None):
        sent.append(json["text"])
        return _Resp()

    import httpx

    monkeypatch.setattr(config, "TELEGRAM_TOKEN", "TESTTOKEN", raising=False)
    monkeypatch.setattr(config, "TELEGRAM_USER_ID", "123456789", raising=False)
    monkeypatch.setattr(httpx, "post", _fake_post)

    digest = _big_digest(400)
    assert notify.send(digest) is True
    assert len(sent) >= 2
    for chunk in sent:
        assert len(chunk) <= notify._CHUNK
        assert chunk.count("<b>") == chunk.count("</b>")
