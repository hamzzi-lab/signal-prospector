"""Central configuration: env loading, paths, tunables.

All configuration comes from the environment (or a local ``.env`` file). Secrets
are never hardcoded: an unset key simply disables the feature that needs it
(e.g. no ``DEEPSEEK_API_KEY`` -> the LLM steps fall back to their offline paths).
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # repository root
DATA_DIR = ROOT / "data"
LOG_DIR = Path(os.environ.get("PROSPECTOR_LOG_DIR") or (ROOT / "logs"))
# Accept PROSPECTOR_DB as an alias of PROSPECTOR_DB_PATH so a natural-guess
# override does not silently hit a different database (operational safety guard).
DB_PATH = (os.environ.get("PROSPECTOR_DB_PATH") or os.environ.get("PROSPECTOR_DB")
           or str(DATA_DIR / "prospector.db"))

_PROJECT_ENV = ROOT / ".env"


def _load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines into os.environ without overwriting existing values."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_env_file(_PROJECT_ENV)


def _get(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


# --- LLM (DeepSeek, OpenAI-compatible chat API) -----------------------------
DEEPSEEK_API_KEY = _get("DEEPSEEK_API_KEY")
DEEPSEEK_URL = _get("DEEPSEEK_URL", "https://api.deepseek.com/v1/chat/completions")
DEEPSEEK_MODEL = _get("DEEPSEEK_MODEL", "deepseek-chat")

# --- Free discovery search (self-hosted SearXNG, no key) --------------------
SEARXNG_URL = _get("SCRAPEKIT_SEARXNG_URL") or _get("SEARXNG_BASE", "http://127.0.0.1:8888")

# --- Telegram digest (optional) ---------------------------------------------
TELEGRAM_TOKEN = _get("TELEGRAM_TOKEN") or _get("TELEGRAM_BOT_TOKEN")
TELEGRAM_USER_ID = _get("TELEGRAM_USER_ID")

# --- Outreach identity ------------------------------------------------------
# Name the drafts are written on behalf of / signed with. Override per install.
SENDER_NAME = _get("SENDER_NAME", "Alex Morgan")

# --- Optional paid fallbacks (off unless keys are present) ------------------
SERPER_API_KEY = _get("SERPER_API_KEY")          # paid Google search, fallback only
FIRECRAWL_CMD = _get("FIRECRAWL_CMD", "firecrawl")

# --- Outbound email (draft-first; only sends when a sender is configured) ---
SMTP_HOST = _get("SMTP_HOST")
SMTP_PORT = int(_get("SMTP_PORT", "587") or "587")
SMTP_USER = _get("SMTP_USER")
SMTP_PASSWORD = _get("SMTP_PASSWORD")
SMTP_FROM = _get("SMTP_FROM") or SMTP_USER
EMAIL_AUTOSEND = _get("EMAIL_AUTOSEND", "0") in ("1", "true", "yes")

# --- CRM (optional, key-gated) ----------------------------------------------
HUBSPOT_TOKEN = _get("HUBSPOT_TOKEN")
PIPEDRIVE_TOKEN = _get("PIPEDRIVE_TOKEN")
PIPEDRIVE_DOMAIN = _get("PIPEDRIVE_DOMAIN")

# --- Web dashboard ----------------------------------------------------------
WEB_PORT = int(_get("PROSPECTOR_WEB_PORT", "8101") or "8101")

# Inbound reply webhook: DISABLED unless this is set. When set, POST /webhook/reply
# requires a matching token (so an email provider's inbound-parse can feed replies).
WEBHOOK_TOKEN = _get("PROSPECTOR_WEBHOOK_TOKEN")

# --- Signal depth -----------------------------------------------------------
# How many of the highest-value signals to deep-extract per run (full article
# body + one LLM pass each). Bounded to keep LLM cost predictable; 0 disables.
DEEPEN_LIMIT = int(_get("PROSPECTOR_DEEPEN_LIMIT", "5") or "5")

# How many company-less social signals to resolve to an actor company per run.
# Highest intent first (competitor_engagement). Bounded; 0 disables.
RESOLVE_SOCIAL_LIMIT = int(_get("PROSPECTOR_RESOLVE_SOCIAL_LIMIT", "20") or "20")

DATA_DIR.mkdir(parents=True, exist_ok=True, mode=0o700)


def _secret_key() -> str:
    """Flask session/flash secret: env first, else a persisted random key.

    A single-tenant tool behind basic_auth still needs a stable secret so flash
    messages and sessions survive a restart. We prefer PROSPECTOR_SECRET_KEY,
    then a random key persisted once to data/.secret_key (gitignored), and only
    fall back to a fixed dev string if the filesystem is unwritable.
    """
    env = _get("PROSPECTOR_SECRET_KEY")
    if env:
        return env
    key_file = DATA_DIR / ".secret_key"
    try:
        if key_file.exists():
            existing = key_file.read_text().strip()
            if existing:
                return existing
        import secrets
        key = secrets.token_hex(32)
        # Owner-only (0o600): a session secret must never be group/world readable.
        fd = os.open(str(key_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(key)
        return key
    except Exception:  # noqa: BLE001 - unwritable fs must not crash the app
        return "prospector-dev-insecure-key"


SECRET_KEY = _secret_key()


def have_llm() -> bool:
    return bool(DEEPSEEK_API_KEY)


def summary() -> dict:
    """Non-secret config snapshot for diagnostics / dashboard footer."""
    return {
        "db_path": DB_PATH,
        "searxng_url": SEARXNG_URL,
        "llm_model": DEEPSEEK_MODEL,
        "llm_configured": have_llm(),
        "telegram_configured": bool(TELEGRAM_TOKEN and TELEGRAM_USER_ID),
        "email_autosend": EMAIL_AUTOSEND,
        "smtp_configured": bool(SMTP_HOST and SMTP_USER),
        "hubspot": bool(HUBSPOT_TOKEN),
        "pipedrive": bool(PIPEDRIVE_TOKEN),
        "serper_fallback": bool(SERPER_API_KEY),
        "web_port": WEB_PORT,
    }
