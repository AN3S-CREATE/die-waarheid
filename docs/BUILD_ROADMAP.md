# Build Roadmap — where we are

Last updated: 2026-12-26
Rule: items are built **in order**. The next item starts only when the previous one
is implemented and verified by tests. Foundations first (2 + 6), because the wizard,
triage, watcher and reviewer all stand on them.

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Guided case wizard (import → transcribe → analyse → review → report, resumable) | Built | `src/cases.py` persisted steps; `/api/cases*` + stage endpoints; React `pages/GuidedWizard.tsx` (progress bar, optimistic import placeholders, archive/erase) |
| 2 | Background job queue (RQ/Redis with in-process fallback) | Built | `src/jobs.py` (SQLite-durable local backend, RQ when `REDIS_URL` set), `/api/jobs*` submit/list/stats/cancel/retry, retries + progress + cancellation |
| 3 | Auto-triage on import (language, model pick, hash dedupe, speaker enrolment) | Built | `src/triage.py` (`detect_language`, `pick_whisper_model`, SHA-256 dedupe, enrol first speakers), `/api/triage` |
| 4 | Watch folder / Drive sync | Built | `src/watcher.py` (stable-size + hash dedupe), `scripts/watch_folder.py`, `/api/cases/{id}/watch*`; Drive via `src/intake.py:collect_drive_files` |
| 5 | Reviewer workspace (ranked findings, keyboard accept/reject, notes audit) | Built | `src/reviewer.py` (`rank_findings`, `collect_findings`, `ReviewStore`), `/api/reviewer/*`, React `pages/ReviewerWorkspace.tsx` (A/R/?/J/K) |
| 6 | Case lifecycle (status, resume, archive, retention countdown, export/erase) | Built | `src/cases.py` (status/stage, archive, erase tombstone, `due_for_erasure`), wizard page shows retention countdown |
| 7 | Report templates + redacted export bundle (PDF/DOCX + manifest) | Built | `src/report_export.py` (executive/detailed/evidence-only, name+identifier redaction, PDF/DOCX when libs present), `POST /api/cases/{id}/export` |
| 8 | Desktop/email/webhook notifications | Built | `src/notifications.py` (webhook, SMTP email, plyer desktop), `POST /api/notify/test` |
| 9 | Intake integrations (email, SFTP/Drive, outbound webhooks) | Built | `src/intake.py` (`.eml` attachments, SFTP list/download via paramiko, Drive collect), outbound via item 8 |
| 10 | Nightly full-stack workflow | Built | `.github/workflows/nightly.yml` (locked deps, full suites incl. legacy AI/pipeline) |
| 11 | Coverage ratchet, SBOM, signed images, release notes | Built | Ratchet in `pytest.ini` (raise-only rule in `docs/TESTING.md`); `release.yml` now emits CycloneDX SBOM, cosign keyless signing, generated release notes |
| 12 | OpenTelemetry + Sentry, Grafana dashboard, alerts | Built | Optional OTEL/Sentry init in `api_server.py` (env-gated), `docs/grafana/die-waarheid-dashboard.json`, `docs/grafana/alerts.yml` |
| 13 | Consolidate Streamlit + React (React primary) | Built | React nav gains Wizard/Reviewer; Streamlit header banner marks React as primary, shared backend/data |
| 14 | Toasts, command palette, saved filters, dark mode, optimistic uploads | Built | `components/Toast.tsx` (+`withToast` replacing silent failures), `components/CommandPalette.tsx` (Ctrl+K), dark-mode toggle persisted, wizard saved last-case + optimistic file placeholders, saved filters via localStorage in wizard |

## Verification

- `test_build_foundations.py`: 23 tests (jobs success/retry/cancel, case lifecycle + resume-after-restart, triage language/model/dedupe, watcher stability, reviewer ranking/decisions, export redaction, email intake, notification no-ops).
- `test_api.py`: 29 tests (full API surface across jobs, cases, triage, watcher, reviewer, export, notifications, intake).
- Frontend lint: clean (0 errors, 0 warnings after `withToast`/`useToast` → `./toast` split + async `.then` loads instead of setState-in-effect).
- Black/isort/flake8: clean on all Python source files.
- YAML/JSON configs valid: nightly.yml, release.yml, Grafana dashboard, Prometheus alerts.

## Architecture decisions (fixed for the whole build)

- **Jobs**: one `JobManager` API. Redis + RQ when `REDIS_URL` is set and importable; otherwise a durable in-process thread queue persisted in SQLite. Same endpoints either way, so multi-worker deployment is a config change, not a rewrite.
- **Cases**: SQLite tables (`cases`, `case_steps`, `review_decisions`, `jobs`) created by SQLAlchemy `create_all`; no migration framework needed at this scale.
- **Wizard state** is derived from case steps, so any step can be resumed after a restart — persistence is the source of truth, not browser state.
- **Privacy**: audit events never contain message content, only ids, sizes and hashes.

## Known follow-ups (not blockers for the foundations)

- Regenerate `requirements.lock` after adding the item 2/7/12 optional deps.
- Feed reviewer findings from chat/evidence engines once their suites land.
- Build/verify the Docker image (daemon unavailable in the audit environment).