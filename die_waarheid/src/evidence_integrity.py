"""
Evidence integrity utilities for Die Waarheid.

Builds SHA-256 manifests for evidence files and verifies them later, giving
investigators a simple chain-of-custody check that does not depend on the
analysis code being trusted.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1


def hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hex digest of a file without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(
    paths: Iterable[Path],
    *,
    case_id: str,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Hash evidence files into a manifest.

    Paths are stored relative to ``base_dir`` when provided, so a manifest
    stays valid when the evidence directory is moved.
    """
    base_dir = Path(base_dir) if base_dir is not None else None
    entries: List[Dict[str, Any]] = []

    for path in sorted(Path(p) for p in paths):
        if not path.is_file():
            raise FileNotFoundError(f"Evidence file not found: {path}")
        stat = path.stat()
        try:
            display_path = str(path.resolve().relative_to(base_dir.resolve())) if base_dir else path.name
        except ValueError:
            display_path = path.name
        # Store portable POSIX-style paths so manifests survive OS moves.
        display_path = display_path.replace("\\", "/")
        entries.append(
            {
                "path": display_path,
                "sha256": hash_file(path),
                "size_bytes": stat.st_size,
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )

    return {
        "manifest_version": MANIFEST_VERSION,
        "case_id": case_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_dir": str(base_dir.resolve()) if base_dir else None,
        "files": entries,
    }


def write_manifest(manifest: Dict[str, Any], output_path: Path) -> Path:
    """Write a manifest as deterministic JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return output_path


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    """Load and minimally validate a manifest."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if data.get("manifest_version") != MANIFEST_VERSION:
        raise ValueError(f"Unsupported manifest version: {data.get('manifest_version')}")
    if not isinstance(data.get("files"), list):
        raise ValueError("Manifest is missing its file list")
    return data


def verify_manifest(manifest_path: Path, evidence_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Verify evidence against a manifest.

    Returns a report with ``ok``, ``verified``, ``missing`` and ``mismatched``
    lists. A missing or altered file never raises; it is reported.
    """
    manifest = load_manifest(manifest_path)
    root = Path(evidence_dir) if evidence_dir else Path(manifest.get("base_dir") or Path(manifest_path).parent)

    verified: List[str] = []
    missing: List[str] = []
    mismatched: List[Dict[str, str]] = []

    for entry in manifest["files"]:
        path = root / entry["path"]
        if not path.is_file():
            missing.append(entry["path"])
            continue
        actual = hash_file(path)
        if actual == entry["sha256"]:
            verified.append(entry["path"])
        else:
            mismatched.append({"path": entry["path"], "expected": entry["sha256"], "actual": actual})

    return {
        "ok": not missing and not mismatched,
        "case_id": manifest.get("case_id"),
        "verified": verified,
        "missing": missing,
        "mismatched": mismatched,
    }
