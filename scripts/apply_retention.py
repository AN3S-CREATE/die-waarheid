#!/usr/bin/env python3
"""Apply the configured data-retention policy.

Defaults to a dry run. Pass --apply to delete expired files; the deletion is
recorded in a hash-chained audit log.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "die_waarheid"))

from config import AUDIO_DIR, LOG_DIR, OUTPUT_DIR, TEMP_DIR  # noqa: E402
from src.privacy import AuditLog, RetentionPolicy, apply_retention  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Purge files older than the retention policy allows.")
    parser.add_argument("--apply", action="store_true", help="Actually delete files (default: dry run).")
    args = parser.parse_args()

    policy = RetentionPolicy.from_env()
    directories = {
        "temp": TEMP_DIR,
        "uploads": AUDIO_DIR,
        "reports": OUTPUT_DIR,
        "logs": LOG_DIR,
    }

    results = apply_retention(policy, directories, dry_run=not args.apply)

    print(f"Retention policy: {policy.as_dict()}")
    for name, count in results.items():
        print(f"  {name}: {count} file(s) {'deleted' if args.apply else 'would be deleted'}")

    if args.apply:
        audit = AuditLog(OUTPUT_DIR / "audit" / "retention_audit.jsonl")
        audit.record("retention_applied", {"policy": policy.as_dict(), "deleted": results})
        print(f"Audit entry written (chain valid: {audit.verify()}).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
