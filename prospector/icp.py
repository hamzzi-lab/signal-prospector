"""ICP definition + transparent lead scoring.

The score answers the central prospecting question: *is this the right buyer AND is now
the right time?*  It folds two axes:

  icp_match     (0..1)  -- right buyer:  title/seniority + industry + geo + size + keywords
  signal_score  (0..1)  -- right time:   strongest recent signal x recency, + stacking bonus

  final score   (0..100) = 100 * (W_SIGNAL*signal_score + W_ICP*icp_match)

Free data is sparse, so MISSING evidence is treated as neutral (it neither helps
nor punishes) — only POSITIVE matches lift the score and explicit EXCLUSIONS sink
it. Every score ships with a human-readable ``reason`` so the dashboard can show
*why* a lead surfaced.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone

W_SIGNAL = 0.55
W_ICP = 0.45

SENIORITY_RANK = {"c_suite": 1.0, "founder": 1.0, "vp": 0.8, "director": 0.65,
                  "head": 0.65, "manager": 0.4, "other": 0.2}

_C_SUITE = ("ceo", "cfo", "coo", "cto", "cmo", "cio", "chro", "cro", "cco", "cpo",
            "cdo", "cso", "chief", "founder", "co-founder", "owner", "president",
            "managing director", "managing partner", "partner")
_VP = ("vp", "vice president", "svp", "evp")
_DIR = ("director", "head of", "general manager", "gm")
_MGR = ("manager", "lead", "principal")


def default_icp(name: str = "default", **over) -> dict:
    cfg = {
        "titles": [],            # explicit target titles (free text, matched loosely)
        "industries": [],        # e.g. ["real estate", "proptech"]
        "sizes": [],             # e.g. ["11-50", "51-200", "201-500"]
        "geos": [],              # e.g. ["Saudi Arabia", "UAE", "GCC", "Riyadh"]
        "keywords": [],          # positive relevance terms
        "exclude_keywords": [],  # disqualifiers
        "competitors": [],       # names used by competitor_engagement detector
        "languages": ["en"],
        "seed_companies": [],
    }
    cfg.update(over)
    cfg["name"] = name
    return cfg


def seniority_of(title: str | None) -> str:
    t = (title or "").lower()
    if not t:
        return "other"
    # Whole-word matching: short abbreviations (cro, cco, cdo) must not match as
    # substrings ("microscope", "accountant", "according") and "lead" must not
    # hit "leadership".
    def _hit(keywords) -> bool:
        return any(re.search(r"\b" + re.escape(k) + r"\b", t) for k in keywords)
    if _hit(_C_SUITE):
        return "c_suite"
    if _hit(_VP):
        return "vp"
    if _hit(_DIR):
        return "director"
    if _hit(_MGR):
        return "manager"
    return "other"


def _contains_any(haystack: str, needles) -> list[str]:
    h = (haystack or "").lower()
    return [n for n in (needles or []) if n and n.lower() in h]


def _contains_any_word(haystack: str, needles) -> list[str]:
    """Like ``_contains_any`` but matches each needle on whole-word boundaries.

    This avoids mid-word false positives (e.g. exclude term "it" hitting
    "Capital") and is what exclusion checks use so a substring buried inside a
    longer word never disqualifies a legitimate lead.
    """
    h = haystack or ""
    out: list[str] = []
    for n in (needles or []):
        if not n:
            continue
        # \b only works around word chars; for needles whose edges are
        # non-word (e.g. "co-founder") fall back to a lenient boundary.
        pattern = r"\b" + re.escape(n) + r"\b"
        if re.search(pattern, h, flags=re.IGNORECASE):
            out.append(n)
    return out


def match_company(company: dict, icp: dict) -> tuple[float, list[str], bool]:
    """Return (company_fit 0..1, reasons, excluded)."""
    text = " ".join(str(company.get(k) or "") for k in
                     ("name", "industry", "size_estimate", "hq_geo", "description", "website"))
    reasons: list[str] = []

    # Exclusions are hard disqualifiers, but they must describe what the company
    # *does*, not what it is *called*. Matching the name would wrongly drop a
    # legit real-estate firm whose brand happens to contain an excluded word
    # (e.g. "Consulting"). So check only firmographic text (industry +
    # description + website) and on whole-word boundaries (so "it" does not
    # hit "Capital").
    firmographic = " ".join(str(company.get(k) or "") for k in
                            ("industry", "description", "website"))
    hit_excl = _contains_any_word(firmographic, icp.get("exclude_keywords"))
    if hit_excl:
        return 0.0, [f"excluded: {', '.join(hit_excl)}"], True

    parts: list[float] = []
    ind = _contains_any(company.get("industry") or company.get("description") or "", icp.get("industries"))
    if icp.get("industries"):
        parts.append(1.0 if ind else 0.0)
        if ind:
            reasons.append(f"industry: {', '.join(ind)}")
    geo = _contains_any(company.get("hq_geo") or text, icp.get("geos"))
    if icp.get("geos"):
        parts.append(1.0 if geo else 0.0)
        if geo:
            reasons.append(f"geo: {', '.join(geo)}")
    if icp.get("sizes"):
        size_ok = (company.get("size_estimate") or "") in icp["sizes"]
        parts.append(1.0 if size_ok else 0.0)
        if size_ok:
            reasons.append(f"size: {company.get('size_estimate')}")
    kw = _contains_any(text, icp.get("keywords"))
    if icp.get("keywords"):
        parts.append(min(1.0, len(kw) / 2.0))
        if kw:
            reasons.append(f"keywords: {', '.join(kw[:3])}")

    # Neutral when no criteria configured / no evidence: 0.5 baseline.
    fit = sum(parts) / len(parts) if parts else 0.5
    return fit, reasons, False


def match_contact(contact: dict | None, icp: dict) -> tuple[float, list[str]]:
    if not contact:
        return 0.4, []  # company-level lead, no person yet -> mild neutral
    title = contact.get("title") or ""
    reasons: list[str] = []
    # explicit title match wins
    titles = icp.get("titles") or []
    if titles and _contains_any(title, titles):
        reasons.append(f"title match: {title}")
        return 1.0, reasons
    rank = SENIORITY_RANK.get(seniority_of(title), 0.2)
    if title:
        reasons.append(f"seniority: {seniority_of(title)}")
    return rank, reasons


def icp_match(company: dict, contact: dict | None, icp: dict) -> tuple[float, list[str], bool]:
    cfit, creasons, excluded = match_company(company, icp)
    if excluded:
        return 0.0, creasons, True
    tfit, treasons = match_contact(contact, icp)
    # Buyer fit weighs the person a bit more than the firmographics.
    score = 0.45 * cfit + 0.55 * tfit
    return score, creasons + treasons, False


def recency_factor(date_iso: str | None, *, now: datetime | None = None) -> float:
    if not date_iso:
        return 0.5
    now = now or datetime.now(timezone.utc)
    try:
        d = datetime.fromisoformat(date_iso.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
    except Exception:
        return 0.5
    age_days = (now - d).total_seconds() / 86400.0
    # A future date (negative age) is not a fresh signal: treat it as stale, not
    # as the most-recent. parse_date already rejects future datelines at the
    # detector choke point; this guards a future date arriving via any other
    # path (e.g. an externally-built signal dict).
    if age_days < 0:
        return 0.15
    if age_days <= 7:
        return 1.0
    if age_days <= 30:
        return 0.85
    if age_days <= 90:
        return 0.55
    if age_days <= 180:
        return 0.3
    return 0.15


def signal_component(signals: list[dict], *, now: datetime | None = None) -> tuple[float, dict | None, list[str]]:
    """Decayed sum of the top few signals (each strength x recency).

    The strongest recent signal dominates, but additional strong, fresh signals
    add a decayed contribution, so 'several real buying signals' beats 'one', and
    the STRENGTH of the secondary signals matters (not merely how many there are).
    """
    if not signals:
        return 0.0, None, ["no recent signal"]
    scored = []
    for s in signals:
        strength = float(s.get("strength") or 0.5)
        rec = recency_factor(s.get("signal_date") or s.get("detected_at"), now=now)
        scored.append((strength * rec, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_val, best = scored[0]
    # Diminishing weights for the 2nd/3rd strongest signals (strength-aware,
    # unlike a flat per-kind count bonus).
    extra = sum(v * w for (v, _s), w in zip(scored[1:], (0.35, 0.12)))
    score = max(0.0, min(1.0, best_val + extra))   # never negative (guards a bad strength)
    kinds = {s.get("kind") for s in signals}
    reasons = []
    if best:
        reasons.append(f"top signal: {best.get('kind')} ({best.get('title') or best.get('summary') or ''})"[:120])
    if len(kinds) > 1:
        reasons.append(f"stacked {len(kinds)} signal types")
    return score, best, reasons


def score_lead(company: dict, contact: dict | None, signals: list[dict], icp: dict,
               *, now: datetime | None = None) -> dict:
    """Composite lead score with explainable rationale."""
    im, ireasons, excluded = icp_match(company, contact, icp)
    if excluded:
        return {"score": 0.0, "icp_match": 0.0, "signal_score": 0.0, "recency_score": 0.0,
                "top_signal": None, "reason": "; ".join(ireasons) or "excluded", "disqualified": True}
    ss, top, sreasons = signal_component(signals, now=now)
    rec = recency_factor((top or {}).get("signal_date") or (top or {}).get("detected_at"), now=now) if top else 0.0
    final = 100.0 * (W_SIGNAL * ss + W_ICP * im)
    reason = "; ".join([r for r in (sreasons + ireasons) if r])
    return {
        "score": round(final, 1),
        "icp_match": round(im, 3),
        "signal_score": round(ss, 3),
        "recency_score": round(rec, 3),
        "top_signal": top,
        "reason": reason,
        "disqualified": False,
    }
