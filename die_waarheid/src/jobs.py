"""
Background job queue (build item 2).

One API, two backends:

- **local** (default): durable SQLite records executed by an in-process worker
  thread pool. Works everywhere, including a single workstation.
- **rq**: when ``REDIS_URL`` is set and ``redis`` + ``rq`` are importable, jobs
  are enqueued on Redis so multiple API/worker processes can share the queue.

Job handlers are callables registered by name; handlers receive
``(payload, job)`` and may call ``job.progress(0..100)`` and
``job.should_cancel()``. Retries, cancellation and status are handled by the
manager, not by handlers.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

STATUSES = ("queued", "running", "succeeded", "failed", "cancelled")
TERMINAL = {"succeeded", "failed", "cancelled"}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class JobCancelled(Exception):
    """Raised by handlers that notice a cancellation request."""


@dataclass
class Job:
    id: str
    kind: str
    payload: Dict[str, Any] = field(default_factory=dict)
    case_id: Optional[str] = None
    max_attempts: int = 3
    status: str = "queued"
    progress: int = 0
    attempts: int = 0
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    cancel_requested: bool = False
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    def set_progress(self, value: int) -> None:
        self.progress = max(0, min(100, int(value)))

    def should_cancel(self) -> bool:
        if self.cancel_requested:
            raise JobCancelled(self.id)
        return False

    def raise_if_cancelled(self) -> None:
        self.should_cancel()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "case_id": self.case_id,
            "status": self.status,
            "progress": self.progress,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "result": self.result,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


Handler = Callable[[Dict[str, Any], Job], Optional[Dict[str, Any]]]


class JobManager:
    """Durable job queue with an optional Redis/RQ backend."""

    def __init__(
        self, database_url: Optional[str] = None, max_workers: int = 2, handlers: Optional[Dict[str, Handler]] = None
    ):
        self.handlers: Dict[str, Handler] = dict(handlers or {})
        self.max_workers = max(1, int(os.getenv("JOB_WORKERS", str(max_workers))))
        self._lock = threading.Lock()
        self._jobs: Dict[str, Job] = {}
        self._executor: Optional[ThreadPoolExecutor] = None
        self.backend = "local"
        self._rq_queue = None
        self._db_error: Optional[str] = None

        try:
            from src.database import DatabaseManager, JobRecord

            self._db = DatabaseManager(database_url)
            self._JobRecord = JobRecord
        except Exception as exc:  # pragma: no cover - exercised only without deps
            logger.warning("JobManager: database unavailable, using in-memory records (%s)", exc)
            self._db = None
            self._JobRecord = None
            self._db_error = str(exc)

        self._maybe_enable_rq()

    # -- backend selection -------------------------------------------------
    def _maybe_enable_rq(self) -> None:
        redis_url = os.getenv("REDIS_URL", "").strip()
        if not redis_url:
            return
        try:
            import redis  # type: ignore
            from rq import Queue  # type: ignore

            conn = redis.from_url(redis_url)
            conn.ping()
            self._rq_queue = Queue("die_waarheid", connection=conn, default_timeout=1800)
            self.backend = "rq"
            logger.info("JobManager: using Redis/RQ backend")
        except Exception as exc:
            logger.warning("JobManager: Redis/RQ unavailable (%s); falling back to local queue", exc)
            self._rq_queue = None
            self.backend = "local"

    def register(self, kind: str, handler: Handler) -> None:
        self.handlers[kind] = handler

    # -- persistence --------------------------------------------------------
    def _persist(self, job: Job) -> None:
        if self._db is None or self._JobRecord is None:
            return
        record_values = {
            "kind": job.kind,
            "case_id": job.case_id,
            "status": job.status,
            "progress": job.progress,
            "attempts": job.attempts,
            "max_attempts": job.max_attempts,
            "payload": job.payload,
            "result": job.result,
            "error": job.error,
            "cancel_requested": job.cancel_requested,
            "updated_at": _utcnow(),
        }
        try:
            with self._db.session_scope() as session:
                record = session.get(self._JobRecord, job.id)
                if record is None:
                    session.add(self._JobRecord(id=job.id, created_at=job.created_at or _utcnow(), **record_values))
                else:
                    for key, value in record_values.items():
                        setattr(record, key, value)
        except Exception as exc:
            logger.warning("JobManager: could not persist job %s (%s)", job.id, exc)

    def _load_from_db(self, job_id: str) -> Optional[Job]:
        if self._db is None or self._JobRecord is None:
            return None
        try:
            with self._db.session_scope() as session:
                record = session.get(self._JobRecord, job_id)
                if record is None:
                    return None
                return Job(
                    id=record.id,
                    kind=record.kind,
                    payload=record.payload or {},
                    case_id=record.case_id,
                    max_attempts=record.max_attempts or 3,
                    status=record.status,
                    progress=record.progress or 0,
                    attempts=record.attempts or 0,
                    result=record.result,
                    error=record.error,
                    cancel_requested=bool(record.cancel_requested),
                    created_at=record.created_at,
                    updated_at=record.updated_at,
                )
        except Exception:
            return None

    def _load_all_from_db(self, limit: int = 200) -> List[Job]:
        if self._db is None or self._JobRecord is None:
            return []
        try:
            with self._db.session_scope() as session:
                records = session.query(self._JobRecord).order_by(self._JobRecord.created_at.desc()).limit(limit).all()
                return [
                    Job(
                        id=r.id,
                        kind=r.kind,
                        payload=r.payload or {},
                        case_id=r.case_id,
                        max_attempts=r.max_attempts or 3,
                        status=r.status,
                        progress=r.progress or 0,
                        attempts=r.attempts or 0,
                        result=r.result,
                        error=r.error,
                        cancel_requested=bool(r.cancel_requested),
                        created_at=r.created_at,
                        updated_at=r.updated_at,
                    )
                    for r in records
                ]
        except Exception:
            return []

    # -- lifecycle ----------------------------------------------------------
    def start(self) -> None:
        if self.backend == "local" and self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="dw-job")
            # Re-queue anything left running by a previous process.
            for job in self._load_all_from_db(limit=500):
                with self._lock:
                    self._jobs[job.id] = job
                if job.status in {"queued", "running"} and not job.cancel_requested:
                    job.status = "queued"
                    self._persist(job)
                    self._executor.submit(self._run_local, job.id)

    def shutdown(self, wait: bool = False) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
            self._executor = None

    def submit(
        self, kind: str, payload: Optional[Dict[str, Any]] = None, case_id: Optional[str] = None, max_attempts: int = 3
    ) -> Job:
        if kind not in self.handlers and self.backend == "rq" and self._rq_queue is not None:
            raise KeyError(f"No handler registered for job kind {kind!r}")
        job = Job(
            id=uuid.uuid4().hex,
            kind=kind,
            payload=dict(payload or {}),
            case_id=case_id,
            max_attempts=max(1, int(max_attempts)),
            created_at=_utcnow(),
            updated_at=_utcnow(),
        )
        with self._lock:
            self._jobs[job.id] = job
        self._persist(job)

        if self.backend == "rq" and self._rq_queue is not None:
            try:
                self._rq_queue.enqueue(self._run_rq_entry, job.id, job_timeout=1800, result_ttl=86400)
                return job
            except Exception as exc:
                logger.warning("JobManager: RQ enqueue failed (%s); running locally", exc)

        if self._executor is None:
            self.start()
        assert self._executor is not None
        self._executor.submit(self._run_local, job.id)
        return job

    # RQ workers call this module-level entry point in their own process.
    @staticmethod
    def _run_rq_entry(job_id: str) -> None:
        manager = get_job_manager()
        manager._execute(job_id)

    def _run_local(self, job_id: str) -> None:
        self._execute(job_id)

    def _execute(self, job_id: str) -> None:
        job = self.get(job_id, _from_db=True)
        if job is None:
            return
        with self._lock:
            self._jobs[job.id] = job

        handler = self.handlers.get(job.kind)
        if handler is None:
            job.status = "failed"
            job.error = f"No handler registered for job kind {job.kind!r}"
            job.updated_at = _utcnow()
            self._persist(job)
            return

        while job.attempts < job.max_attempts:
            if job.cancel_requested:
                job.status = "cancelled"
                job.updated_at = _utcnow()
                self._persist(job)
                return

            job.status = "running"
            job.attempts += 1
            job.updated_at = _utcnow()
            self._persist(job)
            try:
                result = handler(job.payload, job)
                job.result = result
                job.status = "succeeded"
                job.progress = 100
                job.error = None
            except JobCancelled:
                job.status = "cancelled"
            except Exception as exc:  # retries are the manager's job
                job.error = f"{type(exc).__name__}: {exc}"
                job.status = "failed" if job.attempts >= job.max_attempts else "queued"
                logger.exception("Job %s (%s) attempt %s failed", job.id, job.kind, job.attempts)
            job.updated_at = _utcnow()
            self._persist(job)

            if job.status in TERMINAL or job.cancel_requested:
                break
            time.sleep(min(30, 2**job.attempts))  # brief backoff before retry

    # -- queries / control --------------------------------------------------
    def get(self, job_id: str, _from_db: bool = False) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is not None and not job.cancel_requested:
            return job
        loaded = self._load_from_db(job_id)
        if loaded is not None:
            with self._lock:
                self._jobs[job_id] = loaded
            return loaded
        return job

    def list_jobs(self, kind: Optional[str] = None, case_id: Optional[str] = None, limit: int = 100) -> List[Job]:
        jobs = list(self._load_all_from_db(limit=1000))
        seen = {job.id for job in jobs}
        with self._lock:
            for job in self._jobs.values():
                if job.id not in seen:
                    jobs.append(job)
        if kind:
            jobs = [job for job in jobs if job.kind == kind]
        if case_id:
            jobs = [job for job in jobs if job.case_id == case_id]
        jobs.sort(key=lambda job: job.created_at or _utcnow(), reverse=True)
        return jobs[:limit]

    def cancel(self, job_id: str) -> bool:
        job = self.get(job_id, _from_db=True)
        if job is None or job.status in TERMINAL:
            return False
        job.cancel_requested = True
        if job.status == "queued":
            job.status = "cancelled"
        job.updated_at = _utcnow()
        with self._lock:
            self._jobs[job.id] = job
        self._persist(job)
        return True

    def retry(self, job_id: str) -> Optional[Job]:
        job = self.get(job_id, _from_db=True)
        if job is None or job.status == "running":
            return job
        job.status = "queued"
        job.cancel_requested = False
        job.error = None
        job.progress = 0
        job.attempts = 0
        job.updated_at = _utcnow()
        with self._lock:
            self._jobs[job.id] = job
        self._persist(job)
        if self.backend == "rq" and self._rq_queue is not None:
            self._rq_queue.enqueue(self._run_rq_entry, job.id, job_timeout=1800, result_ttl=86400)
        else:
            if self._executor is None:
                self.start()
            assert self._executor is not None
            self._executor.submit(self._run_local, job.id)
        return job

    def stats(self) -> Dict[str, Any]:
        counts: Dict[str, int] = {status: 0 for status in STATUSES}
        for job in self.list_jobs(limit=1000):
            counts[job.status] = counts.get(job.status, 0) + 1
        return {"backend": self.backend, "counts": counts, "handlers": sorted(self.handlers)}


# ---------------------------------------------------------------------------
# Process-wide manager used by the API server
# ---------------------------------------------------------------------------

_MANAGER: Optional[JobManager] = None
_MANAGER_LOCK = threading.Lock()


def get_job_manager() -> JobManager:
    global _MANAGER
    if _MANAGER is None:
        with _MANAGER_LOCK:
            if _MANAGER is None:
                _MANAGER = JobManager()
    return _MANAGER


def reset_job_manager() -> None:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is not None:
            _MANAGER.shutdown(wait=False)
        _MANAGER = None
