"""
Report templates and redacted export bundles (build item 7).

Exports produce a single ZIP containing:

- ``report.md`` (always), ``report.pdf`` / ``report.docx`` when the optional
  libraries are installed (graceful plain-text fallback otherwise),
- ``manifest.json`` — the SHA-256 chain-of-custody manifest from
  :mod:`src.evidence_integrity`,
- ``case.json`` — case metadata with participant names redacted by default.

Redaction is applied to participant names and structured identifiers before
anything is written, so an exported bundle is safe to hand to counsel.
"""

from __future__ import annotations

import io
import json
import logging
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

TEMPLATES = ("executive", "detailed", "evidence-only")


def _redact(value: Any, names: Sequence[str]) -> Any:
    if isinstance(value, str):
        from src.privacy import anonymize_text

        text = anonymize_text(value)
        for name in names:
            if name:
                text = text.replace(name, "[PARTICIPANT]")
        return text
    if isinstance(value, list):
        return [_redact(item, names) for item in value]
    if isinstance(value, dict):
        return {key: _redact(item, names) for key, item in value.items()}
    return value


def render_markdown(case: Dict[str, Any], sections: Dict[str, Any], template: str = "detailed") -> str:
    if template not in TEMPLATES:
        raise ValueError(f"Unknown report template {template!r}; expected one of {TEMPLATES}")
    lines = [
        "# Die Waarheid — Forensic Analysis Report",
        "",
        f"**Case:** {case.get('case_id', 'UNKNOWN')} · **Template:** {template} · "
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Executive summary",
        "",
    ]
    summary = sections.get("summary") or {}
    if isinstance(summary, dict):
        for key, value in summary.items():
            lines.append(f"- **{key}**: {value}")
    else:
        lines.append(str(summary))
    lines.append("")

    if template != "evidence-only":
        profile = sections.get("psychological_profile") or {}
        if profile:
            lines += ["## Psychological profile", "", json.dumps(profile, indent=2, default=str), ""]

    contradictions = sections.get("contradictions") or []
    if template == "detailed" and contradictions:
        lines += ["## Contradictions", ""]
        for item in contradictions:
            lines.append(f"- {item}")
        lines.append("")

    evidence = sections.get("evidence") or []
    if evidence:
        lines += ["## Evidence index", "", "| Evidence | Reliability | Importance | Strength |", "|---|---|---|---|"]
        for entry in evidence:
            if isinstance(entry, dict):
                lines.append(
                    f"| {entry.get('evidence_id', '')} | {entry.get('reliability_rating', '')} "
                    f"| {entry.get('importance_rating', '')} | {entry.get('overall_strength', '')} |"
                )
        lines.append("")

    recommendations = sections.get("recommendations") or []
    if recommendations:
        lines += ["## Recommendations", ""]
        for item in recommendations:
            lines.append(f"- {item}")
        lines.append("")

    lines += [
        "---",
        "",
        "> AI-assisted analysis. Heuristic stress/confidence scores are not deception or",
        "> guilt measures and must be verified by a qualified expert before evidential use.",
        "",
    ]
    return "\n".join(lines)


def render_pdf(markdown: str) -> Optional[bytes]:
    """Render a simple PDF when reportlab is available; otherwise return None."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas

        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=A4)
        y = 800
        for line in markdown.splitlines():
            if y < 60:
                pdf.showPage()
                y = 800
            pdf.drawString(40, y, line[:110])
            y -= 14
        pdf.save()
        return buffer.getvalue()
    except Exception as exc:
        logger.info("PDF rendering unavailable (%s)", exc)
        return None


def render_docx(markdown: str) -> Optional[bytes]:
    """Render a DOCX when python-docx is available; otherwise return None."""
    try:
        from docx import Document

        document = Document()
        for line in markdown.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                document.add_heading(stripped[2:], level=1)
            elif stripped.startswith("## "):
                document.add_heading(stripped[3:], level=2)
            elif stripped:
                document.add_paragraph(stripped)
        buffer = io.BytesIO()
        document.save(buffer)
        return buffer.getvalue()
    except Exception as exc:
        logger.info("DOCX rendering unavailable (%s)", exc)
        return None


def build_redacted_bundle(
    case: Dict[str, Any],
    sections: Dict[str, Any],
    *,
    template: str = "detailed",
    redact: bool = True,
    evidence_files: Optional[Sequence[Path]] = None,
    output_path: Optional[Path] = None,
) -> bytes:
    """
    Build (and optionally write) the export ZIP. Returns its bytes.

    Participant names are redacted when ``redact`` is true (the default).
    """
    names = [str(name) for name in case.get("participants") or []]
    case_out = _redact(case, names) if redact else case
    sections_out = _redact(sections, names) if redact else sections

    markdown = render_markdown(case_out, sections_out, template=template)

    manifest: Dict[str, Any] = {"case_id": case.get("case_id"), "files": []}
    if evidence_files:
        from src.evidence_integrity import hash_file

        for path in evidence_files:
            candidate = Path(path)
            if candidate.is_file():
                manifest["files"].append(
                    {"path": candidate.name, "sha256": hash_file(candidate), "size_bytes": candidate.stat().st_size}
                )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("report.md", markdown)
        archive.writestr("case.json", json.dumps(case_out, indent=2, default=str))
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
        pdf = render_pdf(markdown)
        if pdf:
            archive.writestr("report.pdf", pdf)
        docx = render_docx(markdown)
        if docx:
            archive.writestr("report.docx", docx)
        for entry in manifest["files"]:
            source = next((Path(p) for p in (evidence_files or []) if Path(p).name == entry["path"]), None)
            if source is not None:
                archive.write(source, arcname=f"evidence/{entry['path']}")

    data = buffer.getvalue()
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(data)
    return data
