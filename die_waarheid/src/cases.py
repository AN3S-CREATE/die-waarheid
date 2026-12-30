"""
Case lifecycle and the guided wizard state machine (build items 1 and 6).

A case moves through fixed stages - import -> transcribe -> analyse -> review ->
report. Each stage is a resumable step: the state lives in SQLite, so closing the
browser or restarting the server never loses progress. Cases can be archived
(read-only) and erased (all rows and step state deleted, audit event recorded).
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

STAGES = ("import", "transcribe", "analyse", "review", "report")
STATUSES = ("draft", "active", "archived", "erased")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class CaseError(ValueError):
    """Raised for invalid case operations."""


class CaseManager:
    def __init__(self, database_url: Optional[str] = None):
        from src.database import CaseRecord, CaseStep, DatabaseManager, ReviewDecision

        self._db = DatabaseManager(database_url)
        self._Case = CaseRecord
        self._Step = CaseStep
        self._Decision = ReviewDecision

    # -- creation -----------------------------------------------------------
    def create_case(
        self,
        name: str,
        lawful_basis: Optional[str] = None,
        participants: Optional[Sequence[str]] = None,
        retention_days: Optional[int] = None,
    ) -> Dict[str, Any]:
        case_id = f"CASE-{uuid.uuid4().hex[:8].upper()}"
        erase_after = _utcnow() + timedelta(days=retention_days) if retention_days else None
        with self._db.session_scope() as session:
            record = self._Case(
                case_id=case_id,
                name=name.strip() or case_id,
                status="active",
                stage=STAGES[0],
                lawful_basis=lawful_basis,
                participants=list(participants or []),
                erase_after=erase_after,
            )
            session.add(record)
            session.flush()
            for stage in STAGES:
                session.add(self._Step(case_id=case_id, step=stage, status="pending", detail={}))
        logger.info("Case created: %s", case_id)
        return self.get_case(case_id)

    # -- reads --------------------------------------------------------------
    def get_case(self, case_id: str) -> Dict[str, Any]:
        with self._db.session_scope() as session:
            record = session.query(self._Case).filter(self._Case.case_id == case_id).first()
            if record is None:
                raise CaseError(f"Case not found: {case_id}")
            steps = self._steps(session, case_id)
            return {
                "case_id": record.case_id,
                "name": record.name,
                "status": record.status,
                "stage": record.stage,
                "lawful_basis": record.lawful_basis,
                "participants": record.participants or [],
                "created_at": record.created_at.isoformat() if record.created_at else None,
                "updated_at": record.updated_at.isoformat() if record.updated_at else None,
                "archived_at": record.archived_at.isoformat() if record.archived_at else None,
                "erase_after": record.erase_after.isoformat() if record.erase_after else None,
                "retention_days_remaining": (max(0, (record.erase_after - _utcnow()).days) if record.erase_after else None),
                "steps": steps,
                "wizard": self._wizard_state(record.stage, steps),
            }

    def list_cases(self, status: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._db.session_scope() as session:
            query = session.query(self._Case).order_by(self._Case.created_at.desc())
            if status:
                query = query.filter(self._Case.status == status)
            records = query.limit(limit).all()
            return [
                {
                    "case_id": r.case_id,
                    "name": r.name,
                    "status": r.status,
                    "stage": r.stage,
                    "participants": r.participants or [],
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                    "updated_at": r.updated_at.isoformat() if r.updated_at else None,
                    "erase_after": r.erase_after.isoformat() if r.erase_after else None,
                }
                for r in records
            ]

    def _steps(self, session, case_id: str) -> List[Dict[str, Any]]:
        rows = session.query(self._Step).filter(self._Step.case_id == case_id).all()
        by_step = {row.step: row for row in rows}
        return [
            {
                "step": stage,
                "status": by_step[stage].status if stage in by_step else "pending",
                "detail": (by_step[stage].detail or {}) if stage in by_step else {},
            }
            for stage in STAGES
        ]

    @staticmethod
    def _wizard_state(current_stage: str, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        completed = [step["step"] for step in steps if step["status"] == "succeeded"]
        next_stage = next((stage for stage in STAGES if stage not in completed), "report")
        if current_stage in STAGES and next_stage not in completed:
            next_stage = current_stage if completed else STAGES[0]
        return {
            "completed": completed,
            "next_step": None if len(completed) == len(STAGES) else next_stage,
            "percent_complete": round(100 * len(completed) / len(STAGES)),
            "complete": len(completed) == len(STAGES),
        }

    # -- steps --------------------------------------------------------------
    def set_stage(
        self, case_id: str, stage: str, status: str = "running", detail: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if stage not in STAGES:
            raise CaseError(f"Unknown stage {stage!r}; expected one of {STAGES}")
        if status not in {"pending", "running", "succeeded", "failed"}:
            raise CaseError(f"Unknown step status {status!r}")
        with self._db.session_scope() as session:
            record = session.query(self._Case).filter(self._Case.case_id == case_id).first()
            if record is None:
                raise CaseError(f"Case not found: {case_id}")
            if record.status == "archived":
                raise CaseError(f"Case {case_id} is archived and read-only")
            if record.status == "erased":
                raise CaseError(f"Case {case_id} has been erased")
            record.stage = stage
            step = session.query(self._Step).filter(self._Step.case_id == case_id, self._Step.step == stage).first()
            if step is None:
                step = self._Step(case_id=case_id, step=stage, status=status, detail=detail or {})
                session.add(step)
            else:
                step.status = status
                if detail is not None:
                    step.detail = detail
            if status == "succeeded":
                record.stage = self._next_stage(session, case_id, stage)
            if record.status == "draft" and status in {"running", "succeeded"}:
                record.status = "active"
        return self.get_case(case_id)

    def _next_stage(self, session, case_id: str, finished_stage: str) -> str:
        index = STAGES.index(finished_stage)
        return STAGES[min(index + 1, len(STAGES) - 1)]

    def update_participants(self, case_id: str, participants: Sequence[str]) -> Dict[str, Any]:
        with self._db.session_scope() as session:
            record = session.query(self._Case).filter(self._Case.case_id == case_id).first()
            if record is None:
                raise CaseError(f"Case not found: {case_id}")
            record.participants = [str(p).strip() for p in participants if str(p).strip()]
        return self.get_case(case_id)

    # -- lifecycle ----------------------------------------------------------
    def archive_case(self, case_id: str) -> Dict[str, Any]:
        with self._db.session_scope() as session:
            record = session.query(self._Case).filter(self._Case.case_id == case_id).first()
            if record is None:
                raise CaseError(f"Case not found: {case_id}")
            record.status = "archived"
            record.archived_at = _utcnow()
        logger.info("Case archived: %s", case_id)
        return self.get_case(case_id)

    def unarchive_case(self, case_id: str) -> Dict[str, Any]:
        with self._db.session_scope() as session:
            record = session.query(self._Case).filter(self._Case.case_id == case_id).first()
            if record is None:
                raise CaseError(f"Case not found: {case_id}")
            if record.status == "erased":
                raise CaseError(f"Case {case_id} has been erased")
            record.status = "active"
            record.archived_at = None
        return self.get_case(case_id)

    def erase_case(self, case_id: str) -> Dict[str, Any]:
        """Delete case rows and steps. The tombstone status is kept for audit."""
        with self._db.session_scope() as session:
            record = session.query(self._Case).filter(self._Case.case_id == case_id).first()
            if record is None:
                raise CaseError(f"Case not found: {case_id}")
            session.query(self._Step).filter(self._Step.case_id == case_id).delete(synchronize_session=False)
            session.query(self._Decision).filter(self._Decision.case_id == case_id).delete(synchronize_session=False)
            record.name = "[erased]"
            record.participants = []
            record.lawful_basis = None
            record.status = "erased"
            record.stage = STAGES[0]
        logger.info("Case erased: %s", case_id)
        return self.get_case(case_id)

    def due_for_erasure(self) -> List[str]:
        with self._db.session_scope() as session:
            rows = (
                session.query(self._Case)
                .filter(self._Case.erase_after.isnot(None), self._Case.erase_after <= _utcnow())
                .filter(self._Case.status != "erased")
                .all()
            )
            return [row.case_id for row in rows]
