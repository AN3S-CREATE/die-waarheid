#!/usr/bin/env python3
"""Poll a folder and ingest stable new evidence files (build item 4).

Usage:
    python scripts/watch_folder.py --directory data/inbox --case-id CASE-XXXX

Files are only ingested once their size is stable and their SHA-256 hash is
new. Ingestion records an audit event; transcription is queued as a
background job when the job queue is available.
"""

import argparse
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "die_waarheid"))

from src.watcher import WatchFolderService  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch a folder for new evidence files.")
    parser.add_argument("--directory", required=True, help="Folder to watch (created if missing).")
    parser.add_argument("--case-id", default="MAIN_CASE", help="Case ID recorded with each ingestion.")
    parser.add_argument("--interval", type=float, default=5.0, help="Poll interval in seconds.")
    args = parser.parse_args()

    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)

    queue_note = "queued for triage"

    def on_file(event) -> None:
        logger.info(
            "Ingested %s (%s, %s bytes) for %s — %s", event.path, event.kind, event.size_bytes, args.case_id, queue_note
        )
        try:
            from src.jobs import get_job_manager

            get_job_manager().submit(
                "chat_analyse" if event.kind == "chat" else "transcribe",
                {"path": event.path},
                case_id=args.case_id,
            )
        except Exception as exc:
            logger.warning("Could not queue job for %s: %s", event.path, exc)

    service = WatchFolderService(directory, on_file, poll_interval=args.interval)
    service.start()
    try:
        while True:
            import time

            time.sleep(1)
    except KeyboardInterrupt:
        service.stop()
        logger.info("Watch folder stopped: %s", service.status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
