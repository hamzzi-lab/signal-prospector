"""Website-to-ICP onboarding: paste a URL, get a drafted ICP.

The signature onboarding hook: "enter your website, the agent takes it from there".
Free-first: scrape the site with the injected ``fetch_fn`` (httpx + trafilatura
cascade, no paid API), then ask DeepSeek to infer the ideal-customer-profile of
the businesses this company would SELL to. Never fabricates: an unreadable site
returns an error and a domain-named blank ICP, not invented fields.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
from urllib.parse import urljoin, urlparse

from . import config, icp as icp_mod, llm

# Cap how much of a site we read + how many redirect hops we follow.
_MAX_REDIRECTS = 3

log = logging.getLogger("prospector.onboard")

# The nine ICP list fields the model may populate.
_FIELDS = ("titles", "industries", "geos", "keywords", "exclude_keywords",
           "competitors", "sizes", "languages", "seed_companies")


def _normalize_url(url: str | None) -> str | None:
    """Add a scheme if missing; return None unless it is a plausible http(s) host."""
    url = (url or "").strip()
    if not url:
        return None
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):   # no file:// gopher:// ftp:// ...
        return None
    host = parsed.netloc
    # A real host has a dot and no spaces ("not a url" -> netloc "" after scheme add).
    if not host or " " in host or "." not in host:
        return None
    return url


def _is_safe_url(url: str) -> bool:
    """SSRF guard: http(s) only, and every resolved IP must be a public address.

    Rejects loopback / private / link-local (169.254.x cloud metadata) / reserved
    / multicast / unspecified targets. Resolving the host (not just string checks)
    is what stops a hostname that points at an internal IP.
    """
    try:
        p = urlparse(url)
    except ValueError:
        return False
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    port = p.port or (443 if p.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(p.hostname, port, proto=socket.IPPROTO_TCP)
    except OSError:
        return False
    if not infos:
        return False
    for info in infos:
        try:
            addr = ipaddress.ip_address(info[4][0])
        except ValueError:
            return False
        if (addr.is_private or addr.is_loopback or addr.is_link_local
                or addr.is_reserved or addr.is_multicast or addr.is_unspecified):
            return False
    return True


def _safe_fetch(url: str, *, timeout: int = 20, max_chars: int = 6000) -> str | None:
    """SSRF-safe fetch for onboarding: validate every redirect hop's host is
    public, never hand a raw redirect to a follow-all client. Returns clean text
    (trafilatura) or None. No Playwright (a JS-driven redirect could re-target)."""
    import httpx

    from . import scrape
    current = url
    for _ in range(_MAX_REDIRECTS + 1):
        if not _is_safe_url(current):
            return None
        try:
            r = httpx.get(current, timeout=timeout, follow_redirects=False,
                          headers=scrape._HEADERS)
        except Exception as e:  # noqa: BLE001
            log.debug("safe_fetch failed %s: %s", current, type(e).__name__)
            return None
        if r.status_code in (301, 302, 303, 307, 308):
            loc = r.headers.get("location")
            if not loc:
                return None
            current = urljoin(current, loc)     # re-validated at loop top
            continue
        if r.status_code == 200 and r.text:
            html = r.text[: max_chars * 8]
            try:
                import trafilatura
                text = trafilatura.extract(html, include_links=False,
                                           include_comments=False, favor_recall=True)
                if text:
                    return text
            except Exception:  # noqa: BLE001
                pass
            return scrape._strip_tags(html)
        return None
    return None


def _as_list(value) -> list[str]:
    """Coerce a model field to a clean list of strings (never fabricate)."""
    if isinstance(value, str):
        return [v.strip() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return []


def _llm_draft(text: str, url: str) -> dict | None:
    """Ask DeepSeek to infer the ICP fields. Returns a dict or None on failure."""
    if not config.have_llm():
        return None
    prompt = (
        "You are setting up a B2B prospecting tool. Below is the text of a "
        f"company's website ({url}). Infer that company's IDEAL CUSTOMER PROFILE: "
        "the kind of BUSINESSES it sells to and the PEOPLE who buy. "
        "Base it only on what the site shows; do not invent specifics.\n\n"
        "Return JSON with these keys (each a list of short strings, empty if "
        "unknown): name (a short label for this ICP), titles (buyer job titles), "
        "industries, geos (countries/cities/regions), keywords (positive relevance "
        "terms), exclude_keywords (disqualifiers), competitors (named rivals), "
        "sizes (company size bands like '11-50'), languages (ISO codes like 'en','ar'), "
        "seed_companies (example target accounts).\n\n"
        f"WEBSITE TEXT:\n{text}"
    )
    try:
        data = llm.json_complete(prompt, max_tokens=700, temperature=0.2, timeout=45)
    except Exception as e:  # noqa: BLE001 - fall back to a blank draft
        log.warning("onboard LLM draft failed: %s", type(e).__name__)
        return None
    return data if isinstance(data, dict) else None


def _build(drafted: dict, name_fallback: str) -> dict:
    """Turn a model draft dict into a clean ICP config (never fabricates)."""
    over = {f: _as_list(drafted.get(f)) for f in _FIELDS}
    if not over["languages"]:
        over["languages"] = ["en"]
    name = (str(drafted.get("name") or "").strip()) or name_fallback
    return {"name": name, "config": icp_mod.default_icp(name, **over)}


def _llm_draft_from_description(desc: str) -> dict | None:
    """Infer ICP fields from a one-line description of what the user sells."""
    if not config.have_llm():
        return None
    prompt = (
        "A B2B seller describes what they sell and to whom. Infer their IDEAL "
        "CUSTOMER PROFILE. Use only what the description implies; do not invent "
        "specifics.\n\n"
        "Return JSON with these keys (each a list of short strings, empty if "
        "unknown): name (a short label), titles (buyer job titles), industries, "
        "geos, keywords, exclude_keywords, competitors, sizes (like '11-50'), "
        "languages (ISO codes), seed_companies.\n\n"
        f"DESCRIPTION:\n{desc}"
    )
    try:
        data = llm.json_complete(prompt, max_tokens=600, temperature=0.2, timeout=45)
    except Exception as e:  # noqa: BLE001
        log.warning("onboard description draft failed: %s", type(e).__name__)
        return None
    return data if isinstance(data, dict) else None


def draft_icp_from_text(description: str) -> dict:
    """Draft an ICP from a free-text description (no website needed).

    Returns ``{"name", "config", "source_text"}`` or ``{"error": ...}``.
    """
    desc = (description or "").strip()
    if len(desc) < 8:
        return {"error": "describe what you sell in a sentence or two"}
    built = _build(_llm_draft_from_description(desc) or {}, "My ICP")
    built["source_text"] = desc
    return built


def draft_icp_from_url(url: str, *, fetch_fn=None, max_chars: int = 6000) -> dict:
    """Scrape a company site and draft an ICP config.

    Returns ``{"name", "config", "source_url"}`` on success, or ``{"error": ...}``
    (with a best-effort name/config) when the URL is invalid or unreadable.

    The default fetcher is the SSRF-safe ``_safe_fetch`` (public hosts only,
    validated redirects); tests inject a stub ``fetch_fn`` to stay offline.
    """
    norm = _normalize_url(url)
    if not norm:
        return {"error": "invalid url"}
    if fetch_fn is None:
        fetch_fn = _safe_fetch

    name_guess = urlparse(norm).netloc.split(":")[0].replace("www.", "")
    try:
        text = (fetch_fn(norm) or "").strip()
    except Exception as e:  # noqa: BLE001
        log.warning("onboard fetch failed for %s: %s", norm, type(e).__name__)
        text = ""
    text = text[:max_chars]

    if not text:
        return {"error": "could not read the site", "source_url": norm,
                "name": name_guess, "config": icp_mod.default_icp(name_guess)}

    built = _build(_llm_draft(text, norm) or {}, name_guess)
    built["source_url"] = norm
    return built
