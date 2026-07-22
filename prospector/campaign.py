"""Campaign engine + weekly optimization.

Optimization closes the learning loop: it reads message outcomes
(sent / replied / reply_sentiment), works out what converts (which signal kinds,
which variants, which subjects), and stores a ``best_outreach`` learning that
``outreach.draft_for_lead`` auto-loads on the next generation pass.

It is honest with sparse data: with zero sends it stores nothing misleading and
returns a minimal, truthful summary.
"""

from __future__ import annotations

from . import db


def ensure_campaign(conn, name: str, *, icp_id: int | None = None,
                    channel: str = "email", goal: str | None = None) -> int:
    return db.upsert_campaign(conn, name, icp_id=icp_id, channel=channel, goal=goal)


def _positive(sentiment: str | None) -> bool:
    return (sentiment or "").lower() in ("positive", "objection")


def optimize(conn, *, scope: str = "global", min_sample: int = 3) -> dict:
    """Compute and persist the winning outreach pattern. Returns the summary."""
    rows = [dict(r) for r in conn.execute(
        """SELECT m.id, m.subject, m.variant, m.step, m.language, m.replied,
                  m.reply_sentiment, m.status, s.kind AS signal_kind
           FROM messages m
           LEFT JOIN signals s ON s.id = m.signal_id
           WHERE m.status IN ('sent','approved') OR m.replied=1"""
    ).fetchall()]

    sent = len(rows)
    replied = sum(1 for r in rows if r["replied"])
    positive = sum(1 for r in rows if _positive(r["reply_sentiment"]))
    reply_rate = round(replied / sent, 3) if sent else 0.0

    def _rate_by(field: str) -> list[dict]:
        agg: dict[str, dict] = {}
        for r in rows:
            k = r.get(field) or "n/a"
            a = agg.setdefault(k, {"key": k, "n": 0, "replies": 0})
            a["n"] += 1
            if r["replied"]:
                a["replies"] += 1
        out = []
        for a in agg.values():
            a["rate"] = round(a["replies"] / a["n"], 3) if a["n"] else 0.0
            out.append(a)
        return sorted(out, key=lambda a: (a["rate"], a["n"]), reverse=True)

    by_kind = _rate_by("signal_kind")
    by_variant = _rate_by("variant")

    winning_kinds = [a["key"] for a in by_kind
                     if a["key"] != "n/a" and a["n"] >= min_sample and a["rate"] > 0][:3]
    # best_variant must be a FIRST-TOUCH A/B variant only. Sequence steps store
    # their angle name (follow_up_value / soft_breakup) in the same variant
    # column, and follow-ups (sent only to already-engaged leads) reply at a
    # higher rate, so an unfiltered winner could feed a follow-up angle into a
    # cold first email (fabricating a non-existent 'earlier note'). Restrict the
    # variant aggregation to step-1 A/B rows.
    ft_agg: dict[str, dict] = {}
    for r in rows:
        if (r.get("step") or 1) != 1 or r.get("variant") not in ("A", "B"):
            continue
        a = ft_agg.setdefault(r["variant"], {"key": r["variant"], "n": 0, "replies": 0})
        a["n"] += 1
        if r["replied"]:
            a["replies"] += 1
    for a in ft_agg.values():
        a["rate"] = round(a["replies"] / a["n"], 3) if a["n"] else 0.0
    ft_variants = sorted(ft_agg.values(), key=lambda a: (a["rate"], a["n"]), reverse=True)
    best_variant = next((a["key"] for a in ft_variants
                         if a["n"] >= min_sample and a["rate"] > 0), None)
    winning_subjects = [r["subject"] for r in rows
                        if r["replied"] and _positive(r["reply_sentiment"]) and r["subject"]][:5]

    summary = {
        "sent_or_approved": sent,
        "replied": replied,
        "positive": positive,
        "reply_rate": reply_rate,
        "by_signal_kind": by_kind[:5],
        "by_variant": by_variant[:5],
        "winning_signal_kinds": winning_kinds,
        "best_variant": best_variant,
        "winning_subjects": winning_subjects,
    }

    # Only persist a learning when we actually have evidence (avoid biasing
    # generation on noise). The value shape is what draft_for_lead expects.
    if replied > 0:
        learning = {
            "winning_signal_kinds": winning_kinds,
            "best_variant": best_variant,
            "winning_subjects": winning_subjects,
            "reply_rate": reply_rate,
            "tone_hint": "Lead with the signal type that has converted before; keep it short and specific.",
        }
        db.set_learning(conn, "best_outreach", learning, scope=scope,
                        metric=reply_rate, sample_size=sent)
        summary["persisted"] = True
    else:
        summary["persisted"] = False
    return summary


def current_learnings(conn, scope: str = "global") -> dict | None:
    rec = db.get_learning(conn, "best_outreach", scope=scope)
    if rec and isinstance(rec.get("value"), dict):
        return rec["value"]
    return None


def weekly_report(conn) -> dict:
    """Compact performance snapshot for a digest."""
    base = db.stats(conn)
    kinds = [dict(r) for r in conn.execute(
        "SELECT kind, COUNT(*) AS n FROM signals GROUP BY kind ORDER BY n DESC"
    ).fetchall()]
    # Rank the top 10 by score with NO absolute threshold: a hardcoded
    # min_score=70 exceeded the engine's realistic ceiling, so the dashboard's
    # 'Hottest leads' widget was permanently empty and contradicted the KPI strip.
    top_leads = db.list_leads(conn, limit=10)
    base["signal_mix"] = kinds
    base["top_leads"] = [
        {"company": l["company_name"], "score": l["score"],
         "signal": l.get("signal_kind"), "contact": l.get("contact_name")}
        for l in top_leads
    ]
    base["optimization"] = optimize(conn)
    return base
