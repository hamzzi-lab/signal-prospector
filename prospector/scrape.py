"""Free-first fetch + extract cascade.

fetch_html(url)  -> raw HTML (httpx -> playwright)        (the scrapekit fetch_fn)
fetch_text(url)  -> clean main text via trafilatura       (for LLM extraction)

Order is cheapest-first per the box convention:
  httpx (static)  ->  Playwright (JS render)  ->  Firecrawl (PDFs / last resort).
Every layer fails soft and returns None so the next layer can try; nothing here
raises. PDFs go straight to Firecrawl (opt-in, only if the CLI is installed).
"""

from __future__ import annotations

import json
import logging
import re
import subprocess

import httpx

from . import config

log = logging.getLogger("prospector.scrape")

_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
_HEADERS = {"User-Agent": _UA, "Accept-Language": "en,ar;q=0.8,fr;q=0.6"}

# Consent cookies so a datacenter IP gets the real Google News page (not the EU
# consent wall) when resolving an RSS article wrapper to its source URL.
_GNEWS_COOKIES = {"CONSENT": "YES+cb", "SOCS": "CAESEwgDEgk0ODE3Nzk3MjQaAmVuIAEaBgiA_LyaBg"}
_GNEWS_BATCH = "https://news.google.com/_/DotsSplashUi/data/batchexecute"
_resolve_cache: dict[str, str | None] = {}


def _is_gnews_url(url: str | None) -> bool:
    return bool(url) and "news.google.com/rss/articles/" in url


def _parse_batchexecute_url(text: str) -> str | None:
    """Pull the resolved source URL out of a batchexecute response.

    The body is XSSI-guarded (``)]}'`` prefix) JSON; the Fbv4je row carries a
    JSON-encoded string ``["garturlres", "<url>", 1]``. Returns None on any
    shape we do not recognise (so resolution fails soft)."""
    if not text:
        return None
    start = text.find("[")
    if start < 0:
        return None
    try:
        rows = json.loads(text[start:])
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(rows, list):
        return None
    for row in rows:
        if (isinstance(row, list) and len(row) > 2
                and row[0] == "wrb.fr" and row[1] == "Fbv4je" and isinstance(row[2], str)):
            try:
                inner = json.loads(row[2])
            except (json.JSONDecodeError, ValueError):
                return None
            if isinstance(inner, list) and len(inner) >= 2 and inner[0] == "garturlres":
                return inner[1] or None
    return None


def resolve_gnews_url(url: str) -> str | None:
    """Resolve a Google News RSS article wrapper to its real source URL (free).

    Returns the source URL, or None if ``url`` is not a GNews wrapper or cannot
    be resolved (network error, consent wall, changed format). Cached per URL.
    Fully fail-soft: it never raises, so a broken decoder degrades to fetching
    the wrapper (which yields no confirmed extraction, never wrong data)."""
    if not _is_gnews_url(url):
        return None
    if url in _resolve_cache:
        return _resolve_cache[url]
    resolved = None
    try:
        with httpx.Client(headers=_HEADERS, cookies=_GNEWS_COOKIES,
                          follow_redirects=True, timeout=20) as c:
            html = c.get(url).text
            aid = re.search(r'data-n-a-id="([^"]+)"', html)
            ats = re.search(r'data-n-a-ts="([^"]+)"', html)
            sig = re.search(r'data-n-a-sg="([^"]+)"', html)
            if aid and ats and sig:
                inner = json.dumps([
                    "garturlreq",
                    [["X", "X", ["X", "X"], None, None, 1, 1, "US:en", None, 1,
                      None, None, None, None, None, 0, 1], "X", "X", 1, [1, 1, 1], 1, 1,
                     None, 0, 0, None, 0],
                    aid.group(1), int(ats.group(1)), sig.group(1),
                ])
                freq = json.dumps([[["Fbv4je", inner, None, "generic"]]])
                r = c.post(_GNEWS_BATCH, data={"f.req": freq},
                           headers={"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8"})
                resolved = _parse_batchexecute_url(r.text)
    except Exception as e:  # noqa: BLE001 - resolution must never raise
        log.debug("gnews resolve failed %s: %s", url, type(e).__name__)
        resolved = None
    _resolve_cache[url] = resolved
    return resolved


def _httpx_get(url: str, timeout: int = 20) -> str | None:
    try:
        r = httpx.get(url, timeout=timeout, follow_redirects=True, headers=_HEADERS)
        if r.status_code == 200 and r.text:
            return r.text
    except Exception as e:  # noqa: BLE001
        log.debug("httpx get failed %s: %s", url, type(e).__name__)
    return None


def _playwright_get(url: str, timeout_ms: int = 20000) -> str | None:
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        return None
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=_UA)
            page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
            page.wait_for_timeout(1500)
            html = page.content()
            browser.close()
            return html
    except Exception as e:  # noqa: BLE001
        log.debug("playwright get failed %s: %s", url, type(e).__name__)
        return None


def _firecrawl_get(url: str, timeout: int = 90) -> str | None:
    """Last resort (paid). Only used for PDFs or when explicitly asked."""
    try:
        out = subprocess.run(
            [config.FIRECRAWL_CMD, "scrape", url, "--only-main-content"],
            capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
        return out.stdout or None
    except Exception as e:  # noqa: BLE001
        log.debug("firecrawl failed %s: %s", url, type(e).__name__)
        return None


def fetch_html(url: str, *, render: bool = True, min_len: int = 600) -> str | None:
    """Return raw HTML. httpx first; Playwright if too short and render=True.

    This is the function shape scrapekit hydrators expect as ``fetch_fn``.
    """
    if not url:
        return None
    html = _httpx_get(url)
    if html and len(html) >= min_len:
        return html
    if render:
        rendered = _playwright_get(url)
        if rendered:
            return rendered
    return html  # may be short, may be None — caller decides


def fetch_text(url: str, *, render: bool = True) -> str | None:
    """Return clean main-content text (markdown-ish) via trafilatura.

    PDFs route to Firecrawl. Falls back to a crude tag strip if trafilatura
    returns nothing.
    """
    if not url:
        return None
    # A Google News RSS wrapper has no article text; resolve it to the source URL
    # first (free, fail-soft) so trafilatura sees the real article.
    if _is_gnews_url(url):
        resolved = resolve_gnews_url(url)
        if resolved:
            url = resolved
    low = url.lower()
    if low.endswith(".pdf") or "/brochure/" in low:
        return _firecrawl_get(url)

    html = fetch_html(url, render=render)
    if not html:
        return None
    try:
        import trafilatura
        text = trafilatura.extract(
            html, include_links=False, include_comments=False, favor_recall=True
        )
        if text:
            return text
    except Exception as e:  # noqa: BLE001
        log.debug("trafilatura failed %s: %s", url, type(e).__name__)
    return _strip_tags(html)


def _strip_tags(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        return "\n".join(s for s in (t.strip() for t in soup.get_text("\n").splitlines()) if s)
    except Exception:  # noqa: BLE001
        return ""


def fetch_json(url: str, timeout: int = 20) -> dict | list | None:
    """Fetch a JSON endpoint (cached APIs, __NEXT_DATA__ style feeds)."""
    try:
        r = httpx.get(url, timeout=timeout, follow_redirects=True, headers=_HEADERS)
        if r.status_code == 200:
            return r.json()
    except Exception as e:  # noqa: BLE001
        log.debug("fetch_json failed %s: %s", url, type(e).__name__)
    return None
