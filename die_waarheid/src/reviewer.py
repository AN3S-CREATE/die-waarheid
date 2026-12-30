"""
Reviewer workspace logic (build item 5).

Findings from every engine (stress, contradictions, toxicity, gaslighting,
evidence score) are normalised into one ranked list so a reviewer works a
single queue instead of five tabs. Accept/reject decisions and notes are
persisted and mirrored into the tamper-evident audit log — never message
content, only finding ids and decisions.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

DECISIONS = ("accepted", "rejected", "needs_review")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def make_finding_id(kind: str, ref: str) -> str:
    return f"{kind}:{ref}"


def rank_findings(findings: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Rank findings by severity weight, then recency.

    Each finding needs at least ``kind`` and ``ref``; optional ``score``
    (0-100), ``timestamp`` (datetime or ISO string) and ``detail`` are carried
    through untouched for display.
    """

    def weight(finding: Dict[str, Any]) -> float:
        score = finding.get("score")
        if isinstance(score, (int, float)):
            return float(score)
        kind = str(finding.get("kind", "")).lower()
        return {
            "contradiction": 90.0,
            "evidence_score": 80.0,
            "stress": 70.0,
            "toxicity": 60.0,
            "gaslighting": 60.0,
            "narcissistic": 50.0,
        }.get(kind, 40.0)

    def sort_key(finding: Dict[str, Any]):
        ts = finding.get("timestamp")
        if isinstance(ts, datetime):
            stamp = ts.timestamp()
        elif isinstance(ts, str) and ts:
            try:
                stamp = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
            except ValueError:
                stamp = 0.0
        else:
            stamp = 0.0
        return (weight(finding), stamp)

    ranked = sorted(findings, key=sort_key, reverse=True)
    for index, finding in enumerate(ranked, start=1):
        finding["rank"] = index
        finding["id"] = finding.get("id") or make_finding_id(
            str(finding.get("kind", "finding")), str(finding.get("ref", index))
        )
    return ranked


def collect_findings(
    *,
    analysis_results: Sequence[Dict[str, Any]] = (),
    contradictions: Sequence[Dict[str, Any]] = (),
    evidence_scores: Sequence[Dict[str, Any]] = (),
    profiles: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Normalise engine outputs into one review queue."""
    findings: List[Dict[str, Any]] = []

    for result in analysis_results:
        stress = result.get("stress_level")
        if isinstance(stress, (int, float)):
            findings.append(
                {
                    "kind": "stress",
                    "ref": result.get("filename", "unknown"),
                    "score": float(stress),
                    "timestamp": result.get("created_at"),
                    "detail": {
                        "pitch_volatility": result.get("pitch_volatility"),
                        "silence_ratio": result.get("silence_ratio"),
                    },
                }
            )

    for index, contradiction in enumerate(contradictions):
        findings.append(
            {
                "kind": "contradiction",
                "ref": (
                    contradiction.get("statement1", f"contradiction-{index}")
                    if isinstance(contradiction, dict)
                    else str(index)
                ),
                "score": 90.0,
                "timestamp": contradiction.get("timestamp") if isinstance(contradiction, dict) else None,
                "detail": contradiction if isinstance(contradiction, dict) else {},
            }
        )

    for score in evidence_scores:
        if not isinstance(score, dict):
            continue
        findings.append(
            {
                "kind": "evidence_score",
                "ref": score.get("evidence_id", "evidence"),
                "score": float(score.get("overall_strength", 0) or 0),
                "timestamp": score.get("timestamp"),
                "detail": {
                    "reliability": score.get("reliability_rating"),
                    "importance": score.get("importance_rating"),
                    "strengths": score.get("strengths") or [],
                    "weaknesses": score.get("weaknesses") or [],
                },
            }
        )

    if profiles:
        for sender, profile in profiles.items():
            if not isinstance(profile, dict):
                continue
            for indicator, kind in (
                ("toxicity_indicators", "toxicity"),
                ("gaslighting_indicators", "gaslighting"),
                ("narcissistic_indicators", "narcissistic"),
            ):
                count = profile.get(indicator, 0)
                if isinstance(count, (int, float)) and count > 0:
                    findings.append(
                        {
                            "kind": kind,
                            "ref": sender,
                            "score": min(100.0, float(count) * 20.0),
                            "detail": {"count": int(count)},
                        }
                    )
    return findings


class ReviewStore:
    """Persists reviewer decisions (and mirrors them to the audit log)."""

    def __init__(self, database_url: Optional[str] = None, audit=None):
        from src.database import DatabaseManager, ReviewDecision

        self._db = DatabaseManager(database_url)
        self._Decision = ReviewDecision
        self._audit = audit

    def decide(self, case_id: str, finding_id: str, decision: str, note: str = "", reviewer: str = "") -> Dict[str, Any]:
        if decision not in DECISIONS:
            raise ValueError(f"decision must be one of {DECISIONS}; got {decision!r}")
        if not finding_id.strip():
            raise ValueError("finding_id is required")
        with self._db.session_scope() as session:
            record = self._Decision(
                case_id=case_id,
                finding_id=finding_id,
                decision=decision,
                note=note,
                reviewer=reviewer,
            )
            session.add(record)
            session.flush()
            result = {
                "id": record.id,
                "case_id": record.case_id,
                "finding_id": record.finding_id,
                "decision": record.decision,
                "note": record.note,
                "reviewer": record.reviewer,
                "created_at": record.created_at.isoformat() if record.created_at else None,
            }
        if self._audit is not None:
            try:
                self._audit.record(
                    "review_decision",
                    {"case_id": case_id, "finding_id": finding_id, "decision": decision, "reviewer": reviewer},
                )
            except Exception as exc:  # audit must never break reviewing
                logger.warning("Could not audit review decision: %s", exc)
        return result

    def list_decisions(self, case_id: str) -> List[Dict[str, Any]]:
        with self._db.session_scope() as session:
            rows = (
                session.query(self._Decision)
                .filter(self._Decision.case_id == case_id)
                .order_by(self._Decision.created_at.desc())
                .all()
            )
            return [
                {
                    "id": row.id,
                    "finding_id": row.finding_id,
                    "decision": row.decision,
                    "note": row.note,
                    "reviewer": row.reviewer,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]

    def latest_decisions(self, case_id: str) -> Dict[str, str]:
        latest: Dict[str, str] = {}
        for decision in reversed(self.list_decisions(case_id)):
            latest[decision["finding_id"]] = decision["decision"]
        return latest

    @staticmethod
    def apply_decisions(findings: List[Dict[str, Any]], decisions: Dict[str, str]) -> List[Dict[str, Any]]:
        for finding in findings:
            finding["decision"] = decisions.get(str(finding.get("id", "")))
        return findings
