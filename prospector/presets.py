"""Ready-made ICP presets, so a new user reaches first leads without authoring
nine fields from scratch. Each preset is a set of ``default_icp`` overrides;
``get_preset`` returns a full ICP config you can save as-is or tweak.
"""

from __future__ import annotations

from . import icp as icp_mod

# slug -> (display name, default_icp overrides). Free-text, matched loosely by the
# scorer/detectors; users edit after instantiating.
PRESETS: dict[str, dict] = {
    "ksa-real-estate": {
        "name": "KSA real estate developers",
        "titles": ["CEO", "Managing Director", "Head of Development",
                   "Chief Investment Officer", "Development Director"],
        "industries": ["real estate", "proptech", "construction"],
        "geos": ["Saudi Arabia", "Riyadh", "Jeddah", "GCC"],
        "keywords": ["off-plan", "residential", "master-planned", "mixed-use",
                     "Vision 2030"],
        "competitors": ["ROSHN", "Dar Al Arkan", "Emaar"],
        "languages": ["en", "ar"],
    },
    "saas-founders": {
        "name": "B2B SaaS founders",
        "titles": ["CEO", "Founder", "Co-Founder", "CTO", "Head of Growth"],
        "industries": ["saas", "software", "b2b software"],
        "geos": ["United States", "United Kingdom", "Europe"],
        "keywords": ["series a", "series b", "hiring", "product launch", "expansion"],
        "exclude_keywords": ["student", "course", "bootcamp"],
        "sizes": ["11-50", "51-200"],
        "languages": ["en"],
    },
    "marketing-agency": {
        "name": "Marketing decision-makers",
        "titles": ["CMO", "Head of Marketing", "VP Marketing", "Head of Growth",
                   "Demand Generation"],
        "industries": ["marketing", "advertising", "ecommerce", "consumer brands"],
        "geos": ["United States", "Europe", "GCC"],
        "keywords": ["rebrand", "new campaign", "funding", "expansion", "hiring marketing"],
        "languages": ["en"],
    },
    "ecommerce-dtc": {
        "name": "Ecommerce / DTC brands",
        "titles": ["Founder", "CEO", "Head of Ecommerce", "Head of Retail",
                   "Operations Director"],
        "industries": ["ecommerce", "retail", "consumer goods", "dtc"],
        "geos": ["United States", "Europe", "France"],
        "keywords": ["new collection", "store opening", "funding", "expansion",
                     "marketplace"],
        "languages": ["en", "fr"],
    },
}


def list_presets() -> list[dict]:
    """Return ``[{slug, name, industries}]`` for display."""
    return [{"slug": slug, "name": p["name"],
             "industries": p.get("industries", [])}
            for slug, p in PRESETS.items()]


def get_preset(slug: str, *, name: str | None = None) -> dict | None:
    """Return a full ICP config for ``slug`` (or None). ``name`` overrides the label."""
    over = PRESETS.get((slug or "").strip().lower())
    if not over:
        return None
    over = dict(over)
    display = name or over.pop("name", slug)
    over.pop("name", None)
    return icp_mod.default_icp(display, **over)
