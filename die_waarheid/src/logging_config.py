"""
Structured logging configuration for Die Waarheid.

Provides JSON-formatted logging, rotating file handlers, an in-memory alert
handler for critical errors, and redaction of credentials before anything is
written to disk or stdout.
"""

import json
import logging
import logging.handlers
import os
import re
import sys
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import LOG_DIR

# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------

_REDACTION_PATTERNS = [
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password|authorization)\b\s*[:=]\s*\S+"), r"\1=[REDACTED]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]+"), "Bearer [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), "[REDACTED]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{16,}"), "[REDACTED]"),
]


def redact_sensitive(text: str) -> str:
    """Mask common credential shapes in log text."""
    if not isinstance(text, str):
        return text
    for pattern, replacement in _REDACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


# ---------------------------------------------------------------------------
# Formatters and handlers
# ---------------------------------------------------------------------------


class JSONFormatter(logging.Formatter):
    """Render log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive(record.getMessage()),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        request_id = getattr(record, "request_id", None)
        if request_id:
            payload["request_id"] = request_id
        if record.exc_info:
            payload["exception"] = redact_sensitive(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """Human-readable formatter with credential redaction."""

    def format(self, record: logging.LogRecord) -> str:
        return redact_sensitive(super().format(record))


class AlertHandler(logging.Handler):
    """Capture ERROR and above records in memory for diagnostics."""

    def __init__(self, capacity: int = 100):
        super().__init__(logging.ERROR)
        self.capacity = capacity
        self.alerts: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        alert = {
            'timestamp': datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            'level': record.levelname,
            'message': redact_sensitive(record.getMessage()),
            'module': record.module,
            'function': record.funcName,
        }
        if record.exc_info:
            alert['exception'] = redact_sensitive(self.format(record))

        with self._lock:
            self.alerts.append(alert)
            if len(self.alerts) > self.capacity:
                self.alerts = self.alerts[-self.capacity :]

    def get_alerts(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.alerts)


def _tag_handler(handler: logging.Handler) -> logging.Handler:
    """Mark handlers owned by this module so reconfiguration is safe."""
    handler._die_waarheid_handler = True  # type: ignore[attr-defined]
    return handler


def setup_logging(log_level: Optional[str] = None, enable_json: Optional[bool] = None) -> Dict[str, Any]:
    """
    Configure application logging.

    Args:
        log_level: Logging level; defaults to LOG_LEVEL (INFO).
        enable_json: Use JSON lines; defaults to STRUCTURED_LOGGING (false).

    Returns:
        Dictionary describing the active configuration.
    """
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    log_level = (log_level or os.getenv("LOG_LEVEL", "INFO")).upper()
    if enable_json is None:
        enable_json = os.getenv("STRUCTURED_LOGGING", "false").lower() == "true"

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level, logging.INFO))

    # Remove only handlers this module created on a previous call.
    for handler in root_logger.handlers[:]:
        if getattr(handler, "_die_waarheid_handler", False):
            root_logger.removeHandler(handler)
            handler.close()

    level = getattr(logging, log_level, logging.INFO)
    formatter: logging.Formatter = (
        JSONFormatter()
        if enable_json
        else TextFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    )

    console_handler = _tag_handler(logging.StreamHandler(sys.stdout))
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    log_file = LOG_DIR / f"die_waarheid_{datetime.now().strftime('%Y%m%d')}.log"
    file_handler = _tag_handler(
        logging.handlers.RotatingFileHandler(log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8')
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    error_file = LOG_DIR / f"errors_{datetime.now().strftime('%Y%m%d')}.log"
    error_handler = _tag_handler(
        logging.handlers.RotatingFileHandler(error_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding='utf-8')
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)
    root_logger.addHandler(error_handler)

    alert_handler = _tag_handler(AlertHandler())
    alert_handler.setLevel(logging.ERROR)
    alert_handler.setFormatter(formatter)
    root_logger.addHandler(alert_handler)

    configure_specific_loggers()

    logger = logging.getLogger(__name__)
    logger.info("Logging initialized - level=%s json=%s", log_level, enable_json)

    return {
        'level': log_level,
        'json_format': enable_json,
        'log_file': str(log_file),
        'error_file': str(error_file),
        'alert_handler': alert_handler,
    }


def configure_specific_loggers() -> None:
    """Tune third-party and first-party logger noise."""
    logging.getLogger('src.ai_analyzer').setLevel(logging.INFO)
    logging.getLogger('die_waarheid.src.ai_analyzer').setLevel(logging.INFO)
    logging.getLogger('src.whisper_transcriber').setLevel(logging.DEBUG)
    logging.getLogger('die_waarheid.src.whisper_transcriber').setLevel(logging.DEBUG)
    logging.getLogger('src.forensics').setLevel(logging.DEBUG)
    logging.getLogger('die_waarheid.src.forensics').setLevel(logging.DEBUG)
    logging.getLogger('src.pipeline_processor').setLevel(logging.INFO)
    logging.getLogger('die_waarheid.src.pipeline_processor').setLevel(logging.INFO)

    for noisy in ('urllib3', 'requests', 'matplotlib', 'PIL'):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def setup_error_alerts(email_config: Optional[Dict[str, str]] = None) -> None:
    """Configure error notifications (email delivery is not implemented yet)."""
    logger = logging.getLogger(__name__)
    if email_config:
        logger.warning("Email alerts were requested but delivery is not implemented; alerts stay in AlertHandler")
    else:
        logger.info("Email alerts not configured")
