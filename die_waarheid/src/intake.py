"""
Intake integrations (build item 9).

Three inbound paths land files in the same place the watch folder uses:

- **email**: parse ``.eml`` messages and extract attachments,
- **SFTP**: list/download new files from a remote directory (``paramiko``
  when installed; otherwise a clear error),
- **Drive**: reuse the existing Google Drive handler when credentials exist.

Outbound webhooks live in :mod:`src.notifications`; this module only handles
inbound collection. Nothing here recurses into nested archives.
"""

from __future__ import annotations

import email
import logging
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

MAX_ATTACHMENT_BYTES = 500 * 1024 * 1024
_ALLOWED_SUFFIXES = {".txt", ".md", ".csv", ".json", ".wav", ".mp3", ".opus", ".ogg", ".m4a", ".aac", ".flac", ".zip"}


class IntakeError(ValueError):
    pass


def _safe_name(name: str) -> str:
    cleaned = Path(name or "attachment").name.replace(" ", "_")
    return cleaned or "attachment"


def extract_email_attachments(raw: bytes, output_dir: Path, *, max_bytes: int = MAX_ATTACHMENT_BYTES) -> List[Dict[str, Any]]:
    """Write supported attachments from an RFC-822 message to ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    message = BytesParser(policy=policy.default).parsebytes(raw)

    saved: List[Dict[str, Any]] = []
    for part in message.iter_attachments():
        filename = _safe_name(part.get_filename() or "")
        if Path(filename).suffix.lower() not in _ALLOWED_SUFFIXES:
            continue
        payload = part.get_payload(decode=True) or b""
        if len(payload) > max_bytes:
            saved.append({"name": filename, "skipped": "too_large", "size_bytes": len(payload)})
            continue
        target = output_dir / filename
        counter = 1
        while target.exists():
            target = output_dir / f"{Path(filename).stem}_{counter}{Path(filename).suffix}"
            counter += 1
        target.write_bytes(payload)
        saved.append({"name": target.name, "path": str(target), "size_bytes": len(payload)})
    return saved


def extract_email_file(eml_path: Path, output_dir: Path) -> List[Dict[str, Any]]:
    return extract_email_attachments(Path(eml_path).read_bytes(), output_dir)


def _connect_sftp(
    host: str,
    username: str,
    *,
    password: Optional[str] = None,
    key_path: Optional[str] = None,
    known_hosts_path: Optional[str] = None,
    port: int = 22,
):
    """Create an authenticated Paramiko SSH/SFTP client with strict host-key verification."""
    try:
        import paramiko  # type: ignore
    except ImportError as exc:
        raise IntakeError("paramiko is not installed; install it to use SFTP intake") from exc

    client = paramiko.SSHClient()
    client.load_system_host_keys()
    if known_hosts_path:
        client.load_host_keys(known_hosts_path)
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(
            hostname=host,
            port=port,
            username=username,
            password=password or None,
            key_filename=key_path or None,
            timeout=15,
        )
    except Exception:
        client.close()
        raise
    return client


def list_sftp_files(
    host: str,
    username: str,
    remote_dir: str,
    *,
    password: Optional[str] = None,
    key_path: Optional[str] = None,
    known_hosts_path: Optional[str] = None,
    port: int = 22,
) -> List[Dict[str, Any]]:
    """List supported files on an SFTP server. Requires ``paramiko``."""
    client = _connect_sftp(
        host,
        username,
        password=password,
        key_path=key_path,
        known_hosts_path=known_hosts_path,
        port=port,
    )
    try:
        sftp = client.open_sftp()
        try:
            entries = []
            for entry in sftp.listdir_attr(remote_dir):
                name = entry.filename
                if Path(name).suffix.lower() in _ALLOWED_SUFFIXES and entry.st_size > 0:
                    entries.append({"name": name, "size_bytes": entry.st_size, "modified": entry.st_mtime})
            return sorted(entries, key=lambda item: item["name"])
        finally:
            sftp.close()
    finally:
        client.close()


def download_sftp_files(
    host: str,
    username: str,
    remote_dir: str,
    output_dir: Path,
    names: Sequence[str],
    *,
    password: Optional[str] = None,
    key_path: Optional[str] = None,
    known_hosts_path: Optional[str] = None,
    port: int = 22,
) -> List[Dict[str, Any]]:
    """Download named files from SFTP into ``output_dir``. Requires ``paramiko``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    client = _connect_sftp(
        host,
        username,
        password=password,
        key_path=key_path,
        known_hosts_path=known_hosts_path,
        port=port,
    )
    saved: List[Dict[str, Any]] = []
    try:
        sftp = client.open_sftp()
        try:
            for name in names:
                safe = _safe_name(name)
                if Path(safe).suffix.lower() not in _ALLOWED_SUFFIXES:
                    saved.append({"name": safe, "skipped": "unsupported_type"})
                    continue
                remote = f"{remote_dir.rstrip('/')}/{name}"
                local = output_dir / safe
                sftp.get(remote, str(local))
                saved.append({"name": safe, "path": str(local), "size_bytes": local.stat().st_size})
        finally:
            sftp.close()
    finally:
        client.close()
    return saved


def collect_drive_files(handler: Any = None) -> Dict[str, Any]:
    """
    Pull chat and audio files via the existing Drive handler (item 9).

    Returns counts only; the handler itself decides where files land.
    """
    if handler is None:
        try:
            from src.gdrive_handler import GDriveHandler

            handler = GDriveHandler()
        except Exception as exc:
            raise IntakeError(f"Google Drive handler unavailable: {exc}") from exc

    if not getattr(handler, "authenticated", False):
        ok, message = handler.authenticate()
        if not ok:
            raise IntakeError(message)

    text_files, text_message = handler.download_text_files()
    audio_files, audio_message = handler.download_audio_files()
    return {
        "text_count": len(text_files or []),
        "audio_count": len(audio_files or []),
        "text_message": text_message,
        "audio_message": audio_message,
    }
