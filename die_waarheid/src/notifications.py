"""
Notifications (build item 8).

Channels: webhook (JSON POST), email (SMTP via smtplib) and desktop
(``plyer`` when installed, no-op otherwise). Every channel is best-effort:
a failed notification is logged, never raised into the job that triggered it.
Payloads carry ids and statuses only — never message content.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import smtplib
from email.message import EmailMessage
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def _webhook_url() -> str:
    return os.getenv("WEBHOOK_URL", "").strip()


def _email_recipients() -> List[str]:
    raw = os.getenv("NOTIFY_EMAIL_TO", "").strip()
    return [item.strip() for item in raw.split(",") if item.strip()] if raw else []


def notify_webhook(event: str, payload: Dict[str, Any], *, url: Optional[str] = None, timeout: float = 5.0) -> bool:
    target = url or _webhook_url()
    if not target:
        return False
    parsed = urlparse(target)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        logger.warning("Webhook notification rejected invalid URL scheme (%s): %s", event, parsed.scheme or "<missing>")
        return False
    body = json.dumps({"event": event, **payload}, default=str).encode("utf-8")
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn: Optional[http.client.HTTPConnection] = None
    try:
        conn = conn_cls(parsed.hostname, port=parsed.port, timeout=timeout)
        conn.request(
            "POST",
            path,
            body=body,
            headers={"Content-Type": "application/json", "User-Agent": "DieWaarheid-Notifier/1.0"},
        )
        response = conn.getresponse()
        response.read()
        return 200 <= response.status < 300
    except Exception as exc:
        logger.warning("Webhook notification failed (%s): %s", event, exc)
        return False
    finally:
        if conn is not None:
            conn.close()


def notify_email(subject: str, body: str, *, recipients: Optional[List[str]] = None) -> bool:
    targets = recipients or _email_recipients()
    if not targets:
        return False
    host = os.getenv("SMTP_HOST", "localhost")
    port = int(os.getenv("SMTP_PORT", "25"))
    sender = os.getenv("SMTP_FROM", "die-waarheid@localhost")
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = ", ".join(targets)
    message.set_content(body)
    try:
        with smtplib.SMTP(host, port, timeout=10) as server:
            user = os.getenv("SMTP_USER", "")
            password = os.getenv("SMTP_PASSWORD", "")
            if user:
                server.starttls()
                server.login(user, password)
            server.send_message(message)
        return True
    except Exception as exc:
        logger.warning("Email notification failed (%s): %s", subject, exc)
        return False


def notify_desktop(title: str, message: str) -> bool:
    try:
        from plyer import notification  # type: ignore

        notification.notify(title=title, message=message, app_name="Die Waarheid", timeout=10)
        return True
    except Exception:
        return False


def notify_job_finished(job: Dict[str, Any]) -> Dict[str, bool]:
    """Fan out a job-completion notification to every configured channel."""
    status = job.get("status", "unknown")
    event = "job_succeeded" if status == "succeeded" else "job_failed" if status == "failed" else "job_updated"
    payload = {
        "job_id": job.get("id"),
        "kind": job.get("kind"),
        "case_id": job.get("case_id"),
        "status": status,
        "error": job.get("error"),
    }
    results = {
        "webhook": notify_webhook(event, payload),
        "email": notify_email(
            f"Die Waarheid: {job.get('kind', 'job')} {status}",
            json.dumps(payload, indent=2, default=str),
        ),
        "desktop": notify_desktop("Die Waarheid", f"{job.get('kind', 'Job')} {status}"),
    }
    if any(results.values()):
        logger.info("Job notification sent via %s", [name for name, ok in results.items() if ok])
    return results


def dispatch_webhook(event: str, payload: Dict[str, Any]) -> bool:
    """Outbound webhook helper shared with intake integrations (item 9)."""
    return notify_webhook(event, payload)
