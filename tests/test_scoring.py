"""Scoring upgrade (P3.5): the signal axis is a DECAYED SUM of the top few
signals, not just the single strongest + a flat per-kind count bonus. A company
with several fresh, strong buying signals should outrank one with a single signal
(and the STRENGTH of the secondary signals matters, not merely their count).
"""

from __future__ import annotations

from datetime import datetime, timezone

from prospector import icp as icp_mod

NOW = datetime(2026, 6, 2, tzinfo=timezone.utc)


def _sig(kind, strength, date="2026-06-01"):
    return {"kind": kind, "strength": strength, "signal_date": date,
            "title": f"{kind} event"}


def test_single_signal_is_strength_times_recency():
    score, best, _ = icp_mod.signal_component([_sig("funding", 0.9)], now=NOW)
    assert 0.85 <= score <= 0.95           # ~0.9 * recency(1.0)
    assert best["kind"] == "funding"


def test_multiple_signals_outrank_single():
    one = icp_mod.signal_component([_sig("funding", 0.9)], now=NOW)[0]
    many = icp_mod.signal_component(
        [_sig("funding", 0.9), _sig("hiring", 0.8), _sig("expansion", 0.7)],
        now=NOW)[0]
    assert many > one
    assert many <= 1.0


def test_secondary_signal_strength_matters_not_just_count():
    weak2 = icp_mod.signal_component(
        [_sig("funding", 0.9), _sig("news", 0.2)], now=NOW)[0]
    strong2 = icp_mod.signal_component(
        [_sig("funding", 0.9), _sig("leadership_change", 0.85)], now=NOW)[0]
    assert strong2 > weak2


def test_top_signal_is_the_strongest_recent():
    _, best, _ = icp_mod.signal_component(
        [_sig("news", 0.45), _sig("funding", 0.95)], now=NOW)
    assert best["kind"] == "funding"


def test_no_signals_is_zero():
    score, best, _ = icp_mod.signal_component([], now=NOW)
    assert score == 0.0 and best is None
