"""
Watch-folder ingestion (build item 4).

Polls a directory for new evidence files. A file is only ingested once its
size has been stable for one poll cycle (so a half-copied export is never
parsed), and content hashes prevent re-ingesting the same file twice.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".txt", ".md", ".csv", ".json", ".wav", ".mp3", ".opus", ".ogg", ".m4a", ".aac", ".flac"}


@dataclass
class WatchEvent:
    path: str
    size_bytes: int
    sha256: str
    kind: str  # chat | audio

    def to_dict(self) -> Dict[str, Any]:
        return {"path": self.path, "size_bytes": self.size_bytes, "sha256": self.sha256, "kind": self.kind}


@dataclass
class _Pending:
    size: int
    seen_at: float


class WatchFolderService:
    """
    Polls ``directory`` and forwards stable new files to ``on_file``.

    ``on_file`` receives a :class:`WatchEvent`. ``hash_fn`` is injectable for
    tests; by default the SHA-256 from :mod:`src.triage` is used.
    """

    def __init__(
        self,
        directory: Path,
        on_file: Callable[[WatchEvent], None],
        *,
        poll_interval: float = 5.0,
        stable_seconds: float = 2.0,
        recursive: bool = True,
    ):
        self.directory = Path(directory)
        self.on_file = on_file
        self.poll_interval = max(0.5, float(poll_interval))
        self.stable_seconds = max(0.0, float(stable_seconds))
        self.recursive = recursive
        self._pending: Dict[Path, _Pending] = {}
        self._seen_hashes: Set[str] = set()
        self._seen_paths: Set[Path] = set()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.events: List[WatchEvent] = []
        self.errors: List[str] = []

    # -- classification ------------------------------------------------------
    @staticmethod
    def classify(path: Path) -> str:
        return "audio" if path.suffix.lower() in {".wav", ".mp3", ".opus", ".ogg", ".m4a", ".aac", ".flac"} else "chat"

    def _iter_files(self) -> List[Path]:
        if not self.directory.exists():
            return []
        iterator = self.directory.rglob("*") if self.recursive else self.directory.glob("*")
        return [p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES]

    def _hash(self, path: Path) -> str:
        try:
            from src.triage import hash_file

            return hash_file(path)
        except Exception:
            return f"{path.stat().st_size}:{path.stat().st_mtime_ns}"

    # -- one poll cycle (also used directly by tests) -------------------------
    def scan_once(self, now: Optional[float] = None) -> List[WatchEvent]:
        now = time.time() if now is None else now
        emitted: List[WatchEvent] = []

        for path in self._iter_files():
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if size == 0:
                continue

            pending = self._pending.get(path)
            if pending is None or pending.size != size:
                self._pending[path] = _Pending(size=size, seen_at=now)
                continue
            if now - pending.seen_at < self.stable_seconds:
                continue

            digest = self._hash(path)
            del self._pending[path]
            if digest in self._seen_hashes:
                logger.debug("Watch folder: duplicate skipped %s", path.name)
                continue
            self._seen_hashes.add(digest)
            self._seen_paths.add(path)

            event = WatchEvent(path=str(path), size_bytes=size, sha256=digest, kind=self.classify(path))
            emitted.append(event)
            self.events.append(event)
            try:
                self.on_file(event)
            except Exception as exc:
                self.errors.append(f"{path}: {exc}")
                logger.exception("Watch folder handler failed for %s", path)

        # Forget pending entries for files that disappeared.
        alive = {p.resolve() if p.exists() else p for p in self._iter_files()}
        for pending_path in list(self._pending):
            key = pending_path.resolve() if pending_path.exists() else pending_path
            if key not in alive and pending_path not in alive:
                del self._pending[pending_path]
        return emitted

    # -- background loop ------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="dw-watch-folder", daemon=True)
        self._thread.start()
        logger.info("Watch folder started: %s", self.directory)

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.scan_once()
            except Exception as exc:
                logger.warning("Watch folder scan failed: %s", exc)
            self._stop.wait(self.poll_interval)

    def status(self) -> Dict[str, Any]:
        return {
            "directory": str(self.directory),
            "running": bool(self._thread and self._thread.is_alive()),
            "pending": len(self._pending),
            "ingested": len(self.events),
            "errors": self.errors[-10:],
        }


# Process-wide registry used by the API server (item 4 endpoints).
_SERVICES: Dict[str, WatchFolderService] = {}
_SERVICES_LOCK = threading.Lock()


def register_watch_service(case_id: str, service: WatchFolderService) -> None:
    with _SERVICES_LOCK:
        _SERVICES[case_id] = service


def get_watch_service(case_id: str) -> Optional[WatchFolderService]:
    with _SERVICES_LOCK:
        return _SERVICES.get(case_id)


def stop_all_watch_services() -> None:
    with _SERVICES_LOCK:
        services = list(_SERVICES.values())
        _SERVICES.clear()
    for service in services:
        service.stop()
