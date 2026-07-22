"""Optional SMTP send. Draft-first remains the default: nothing goes out unless
``EMAIL_AUTOSEND=1`` AND SMTP is configured AND a human approved the message.

Plain-text email only. LinkedIn is never auto-sent. Open-tracking (needs HTML
email) and IMAP reply polling (needs a dedicated inbox) are intentionally left
out until those credentials are provided.
"""

from __future__ import annotations

import logging
from email.message import EmailMessage

from . import config

log = logging.getLogger("prospector.email_send")


class EmailNotConfigured(Exception):
    """Raised when a send is attempted without EMAIL_AUTOSEND + SMTP configured."""


def can_send() -> bool:
    return bool(config.EMAIL_AUTOSEND and config.SMTP_HOST and config.SMTP_USER)


def send(to: str, subject: str, body: str, *, from_addr: str | None = None) -> bool:
    """Send a plain-text email via configured SMTP. Raises EmailNotConfigured if
    sending is off, ValueError on a bad recipient."""
    if not can_send():
        raise EmailNotConfigured("EMAIL_AUTOSEND is off or SMTP is not configured")
    if not to or "@" not in to:
        raise ValueError(f"invalid recipient: {to!r}")

    import smtplib  # local import so tests can monkeypatch sys.modules['smtplib']

    msg = EmailMessage()
    msg["From"] = from_addr or config.SMTP_FROM or config.SMTP_USER
    msg["To"] = to
    msg["Subject"] = subject or ""
    msg.set_content(body or "")

    with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=30) as server:
        server.starttls()
        server.login(config.SMTP_USER, config.SMTP_PASSWORD)
        server.send_message(msg)
    log.info("sent email to %s (subject=%r)", to, (subject or "")[:60])
    return True
