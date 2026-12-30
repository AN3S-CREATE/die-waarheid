"""
POPIA-oriented privacy utilities for Die Waarheid.

Provides data classification, anonymisation/pseudonymisation, retention
enforcement and a tamper-evident audit log. This module contains no
network calls and never logs raw personal data.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classification (POPIA)
# ---------------------------------------------------------------------------


class DataClassification(str, Enum):
    """POPIA-aligned sensitivity levels."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    # Sections 26/27: special personal information (health, sex life,
    # biometrics, ...), which forensic audio/chat evidence routinely contains.
    SPECIAL_PERSONAL = "special_personal"


# ---------------------------------------------------------------------------
# Anonymisation
# ---------------------------------------------------------------------------

_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "sa_id_number": re.compile(r"\b\d{13}\b"),
    "sa_phone": re.compile(r"(?<!\d)(?:\+27|0)\s?\d{2}\s?\d{3}\s?\d{4}(?!\d)"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}

_REDACTION_TOKEN = "[REDACTED:{kind}]"


def anonymize_text(text: str, *, redact_names: bool = False) -> str:
    """
    Redact structured identifiers from free text.

    Names are only removed when ``redact_names`` is set, because naive name
    detection destroys forensic meaning; callers with a participant list
    should pass it through :func:`pseudonymize` instead.
    """
    if not isinstance(text, str) or not text:
        return text

    for kind, pattern in _PATTERNS.items():
        text = pattern.sub(_REDACTION_TOKEN.format(kind=kind), text)

    if redact_names:
        text = re.sub(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b", "[REDACTED:name]", text)

    return text


def pseudonymize(value: str, salt: Optional[str] = None) -> str:
    """Deterministic, keyed pseudonym for correlating records without names."""
    salt = salt if salt is not None else os.getenv("PSEUDONYM_SALT", "die-waarheid-local-salt")
    return hmac.new(salt.encode("utf-8"), value.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Retention
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetentionPolicy:
    """Retention windows. Defaults are conservative for local deployments."""

    temp_hours: int = 24
    uploads_days: int = 30
    reports_days: int = 365
    logs_days: int = 90
    audit_days: int = 365 * 7

    def __post_init__(self) -> None:
        for name in ("temp_hours", "uploads_days", "reports_days", "logs_days", "audit_days"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")

    @classmethod
    def from_env(cls) -> "RetentionPolicy":
        return cls(
            temp_hours=int(os.getenv("RETENTION_TEMP_HOURS", "24")),
            uploads_days=int(os.getenv("RETENTION_UPLOADS_DAYS", "30")),
            reports_days=int(os.getenv("RETENTION_REPORTS_DAYS", "365")),
            logs_days=int(os.getenv("RETENTION_LOGS_DAYS", "90")),
            audit_days=int(os.getenv("RETENTION_AUDIT_DAYS", "2555")),
        )

    def as_dict(self) -> Dict[str, int]:
        return {
            "temp_hours": self.temp_hours,
            "uploads_days": self.uploads_days,
            "reports_days": self.reports_days,
            "logs_days": self.logs_days,
            "audit_days": self.audit_days,
        }


def purge_expired(directory: Path, max_age: timedelta, *, dry_run: bool = False) -> int:
    """Delete files older than ``max_age`` under ``directory``. Returns count."""
    directory = Path(directory)
    if not directory.exists():
        return 0

    cutoff = time.time() - max_age.total_seconds()
    removed = 0
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        try:
            if path.stat().st_mtime >= cutoff:
                continue
            if not dry_run:
                path.unlink()
            removed += 1
        except OSError as exc:  # file locked or already gone
            logger.warning("Could not purge %s: %s", path, exc)
    return removed


def apply_retention(
    policy: Optional[RetentionPolicy] = None,
    directories: Optional[Dict[str, Path]] = None,
    *,
    dry_run: bool = False,
) -> Dict[str, int]:
    """
    Apply the retention policy to known data directories.

    ``directories`` maps a policy window name (temp, uploads, reports, logs,
    audit) to a filesystem path. Missing directories are skipped.
    """
    policy = policy or RetentionPolicy.from_env()
    directories = directories or {}
    windows = {
        "temp": timedelta(hours=policy.temp_hours),
        "uploads": timedelta(days=policy.uploads_days),
        "reports": timedelta(days=policy.reports_days),
        "logs": timedelta(days=policy.logs_days),
        "audit": timedelta(days=policy.audit_days),
    }

    results: Dict[str, int] = {}
    for name, path in directories.items():
        window = windows.get(name)
        if window is None or path is None:
            continue
        results[name] = purge_expired(Path(path), window, dry_run=dry_run)
    return results


# ---------------------------------------------------------------------------
# Tamper-evident audit log
# ---------------------------------------------------------------------------


class AuditLog:
    """
    Append-only JSONL audit log with a SHA-256 hash chain.

    Each entry contains the hash of the previous entry, so removing or editing
    any record breaks verification of every later record.
    """

    GENESIS = "0" * 64

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str:
        if not self.path.exists():
            return self.GENESIS
        last = self.GENESIS
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    last = json.loads(line)["hash"]
        return last

    def record(self, event: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Append one audit entry and return it."""
        prev_hash = self._last_hash()
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "details": details or {},
            "prev_hash": prev_hash,
        }
        canonical = json.dumps(entry, sort_keys=True, ensure_ascii=False).encode("utf-8")
        entry["hash"] = hashlib.sha256(canonical).hexdigest()
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def verify(self) -> bool:
        """Return True when the whole chain is intact."""
        if not self.path.exists():
            return True
        expected_prev = self.GENESIS
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                stored_hash = entry.pop("hash")
                if entry.get("prev_hash") != expected_prev:
                    return False
                canonical = json.dumps(entry, sort_keys=True, ensure_ascii=False).encode("utf-8")
                if hashlib.sha256(canonical).hexdigest() != stored_hash:
                    return False
                expected_prev = stored_hash
        return True
