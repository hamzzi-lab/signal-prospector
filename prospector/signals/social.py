"""Social/news engagement detector (free-first, via scrapekit).

Surfaces two buying-intent signals through the scrapekit social engine:

  post_engagement        a relevant account/topic posted about our space
  competitor_engagement  a post mentioning one of the ICP's named competitors

Both run on the *free* path: ``news.harvest(..., hydrate=False)`` discovers
hydrate-able LinkedIn / X / YouTube / Reddit URLs through the injected
``search_fn`` (SearXNG) and carries the SERP snippet as the post text. No paid
API, no live hydration, fully offline-testable.

These signals are topical / account-level: the engine does not reliably know
which *company* authored a SERP hit, so ``company_name`` is left None unless the
post author clearly looks like an organization. We NEVER fabricate a company
name to fill the slot (an unattributed topical signal is still useful for ICP
scoring and gets resolved to a company later in the pipeline if possible).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

from . import base
from .base import Signal

log = logging.getLogger("prospector.signals.social")

# Subjects whose posts map to competitor_engagement are tagged with this name
# prefix so we can recover the mapping from each post's matched_subject after a
# harvest run (SocialPost carries no link back to the Subject object itself).
_COMPETITOR_PREFIX = "competitor:"

# Heuristics to decide whether a free-text author string names an organization
# (-> keep as company_name) or a person (-> keep as contact_name). We stay
# conservative: ambiguous authors stay None on both axes (never fabricate).
_ORG_TOKENS = (
    "inc", "inc.", "llc", "ltd", "ltd.", "plc", "gmbh", "co", "co.", "corp",
    "corp.", "company", "group", "holding", "holdings", "technologies", "tech",
    "solutions", "systems", "labs", "studio", "agency", "partners", "ventures",
    "capital", "bank", "real estate", "properties", "developments",
    "development", "contracting", "consulting", "industries", "international",
    "global", "media", "software", "digital", "ai", "consultants",
)


def _is_org_like(name: str) -> bool:
    """True if ``name`` looks like an organization rather than a person.

    Conservative on single tokens: a lone "Khalid" / "@khalid" is a first name
    or handle, NOT a company, so we return False (company stays None) unless the
    token itself carries an explicit org signal (Inc/LLC/Ltd/Group/Holding/Co/
    Capital/Bank/Fund/...). Multi-word names are org-like only when a token is an
    org signal; otherwise ("Jane Smith") they are a person. Never fabricate.
    """
    n = (name or "").strip()
    if not n:
        return False
    low = n.lower()
    tokens = re.split(r"[\s\-_/]+", low)
    has_org_signal = any(t.strip(".,") in _ORG_TOKENS for t in tokens)
    if has_org_signal:
        return True
    # A single bare token with NO org signal (a first name or a handle like
    # "Khalid") is not a company -> stay None rather than fabricate one.
    return False


def _looks_like_person(name: str) -> bool:
    """True if ``name`` looks like a person's name (2 to 3 capitalized words)."""
    n = (name or "").strip()
    if not n or _is_org_like(n):
        return False
    words = n.split()
    if 2 <= len(words) <= 3 and all(w[:1].isalpha() for w in words):
        return True
    return False


def _post_date(post: Any) -> str | None:
    """Best-effort event date. Spec asks for ``post.date``; the scrapekit
    SocialPost field is ``posted_at`` -- try both, never fabricate."""
    raw = getattr(post, "date", None) or getattr(post, "posted_at", None)
    return base.parse_date(raw)


def _author_of(post: Any) -> str | None:
    a = getattr(post, "author", None) or getattr(post, "handle", None)
    a = (a or "").strip() if isinstance(a, str) else None
    return a or None


def _build_subjects(icp: dict):
    """Build the topic subject plus one subject per named competitor.

    Returns ``(subjects, competitor_subject_names)`` where the second element is
    the set of Subject.name values that should map to competitor_engagement.
    """
    from scrapekit.social.subjects import Subject

    langs = tuple(icp.get("languages") or ["en"])
    topic_kw = list(icp.get("keywords") or icp.get("industries") or [])

    subjects = []
    competitor_names: set[str] = set()

    if topic_kw:
        subjects.append(
            Subject(
                name="topic",
                keywords=tuple(topic_kw),
                langs=langs,
                since_days=30,
            )
        )

    for comp in icp.get("competitors") or []:
        comp = (comp or "").strip()
        if not comp:
            continue
        # Each competitor subject carries the competitor name as its sole
        # keyword so the dorks search for posts mentioning that competitor.
        sub_name = f"{_COMPETITOR_PREFIX}{comp}"
        subjects.append(
            Subject(
                name=sub_name,
                keywords=(comp,),
                langs=langs,
                since_days=30,
            )
        )
        competitor_names.add(sub_name)

    return subjects, competitor_names


class SocialDetector:
    name = "social"
    kind = "post_engagement"

    def detect(
        self,
        icp: dict,
        *,
        search_fn: Callable[..., Any],
        fetch_fn: Callable[..., Any] | None = None,
        limit: int = 20,
    ) -> list[Signal]:
        try:
            from scrapekit.social import news
        except Exception as e:  # noqa: BLE001 - scrapekit missing/broken: degrade
            log.warning("scrapekit social unavailable: %s", type(e).__name__)
            return []

        subjects, competitor_names = self._safe_build(icp)
        if not subjects:
            return []

        try:
            posts = news.harvest(
                subjects,
                search_fn=search_fn,
                fetch_fn=fetch_fn,
                hydrate=False,          # free + offline: text comes from SERP hint
                limit_per_query=limit,
            )
        except Exception as e:  # noqa: BLE001 - a harvest blow-up must never raise
            log.warning("social harvest failed: %s", type(e).__name__)
            return []

        signals: list[Signal] = []
        for post in posts or []:
            sig = self._map_post(post, competitor_names)
            if sig is not None:
                signals.append(sig)
        return signals

    @staticmethod
    def _safe_build(icp: dict):
        try:
            return _build_subjects(icp)
        except Exception as e:  # noqa: BLE001 - bad ICP config must not raise
            log.warning("social subject build failed: %s", type(e).__name__)
            return [], set()

    @staticmethod
    def _map_post(post: Any, competitor_names: set[str]) -> Signal | None:
        url = (getattr(post, "url", None) or "").strip()
        if not url:
            return None  # a signal without a source URL is unusable / undedupable

        matched_subject = getattr(post, "matched_subject", None)
        is_competitor = (
            isinstance(matched_subject, str)
            and matched_subject.startswith(_COMPETITOR_PREFIX)
        ) or (matched_subject in competitor_names)
        kind = "competitor_engagement" if is_competitor else "post_engagement"

        text = (getattr(post, "text", None) or "").strip()
        title = text[:80] if text else None
        summary = text or None

        platform = getattr(post, "platform", None) or "social"
        source = f"social:{platform}"

        author = _author_of(post)
        company_name = author if author and _is_org_like(author) else None
        contact_name = author if author and _looks_like_person(author) else None

        return Signal(
            kind=kind,
            title=title,
            summary=summary,
            url=url,
            source=source,
            signal_date=_post_date(post),
            company_name=company_name,
            contact_name=contact_name,
            raw=post.to_compact() if hasattr(post, "to_compact") else None,
        )


detector = SocialDetector()
