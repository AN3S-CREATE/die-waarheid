# Operations Runbook

## Service map

| Process | Start | Port | Health |
| --- | --- | --- | --- |
| FastAPI | `cd die_waarheid && python -m uvicorn api_server:app --port 8000` | 8000 | `GET /api/health` (200 healthy, 503 degraded) |
| Streamlit | `python -m streamlit run die_waarheid/app.py --server.port 8501` | 8501 | `GET /_stcore/health` |
| React dev | `cd frontend && npm run dev` | 3000 | page load |
| All | `python die_waarheid/launcher.py` | - | - |

The API health endpoint reports component status. A `degraded` response means the
forensics engine or speaker system failed to initialize; check the logs before
accepting work.

## Deploy (Docker)

```bash
docker compose up --build -d          # Streamlit :8501 and API :8000
docker compose --profile production up -d   # + Postgres, Redis, Nginx
docker compose logs -f die-waarheid
docker compose ps
```

The image installs from `requirements.lock`. Rebuild after dependency changes.

## Configuration

- Copy `.env.example` to `.env`; never commit `.env`.
- `ENVIRONMENT=production` makes `API_KEY` mandatory and rejects wildcard CORS.
- `frontend/.env` must use the same `VITE_API_KEY` as the backend `API_KEY`.

## Logs

- Application: `die_waarheid/logs/die_waarheid_YYYYMMDD.log` (rotating, 10 MB x 5)
- Errors: `die_waarheid/logs/errors_YYYYMMDD.log` (rotating, 5 MB x 3)
- Container: `docker compose logs -f`
- Set `STRUCTURED_LOGGING=true` for JSON lines suitable for a log drain.

Credentials are redacted. If you suspect a leak, rotate the affected key and search
the logs for `[REDACTED]` context.

## Metrics

- `GET /api/metrics` - Prometheus text (bearer auth)
- `GET /api/metrics/summary` - JSON snapshot

Metrics are per process. Scrape every worker or aggregate at the platform level.

## Backup and restore

Back up at least:

- `die_waarheid/data/` (media, output, reports)
- the SQL database (`DATABASE_URL`) and `investigations.db`
- the audit log path
- `.env` (store in a secret manager, not with the data)

```bash
# SQLite safe copy while running
sqlite3 die_waarheid/data/temp/die_waarheid.db ".backup backup.db"

# Restore
cp backup.db die_waarheid/data/temp/die_waarheid.db
```

Test a restore quarterly. Verify evidence manifests with
`src.evidence_integrity.verify_manifest` after any move.

## Retention purge

Retention windows are environment-driven. The operational helper is dry-run by
default:

```bash
python scripts/apply_retention.py          # show what would be deleted
python scripts/apply_retention.py --apply  # delete and write an audit entry
```

Schedule it (cron/Task Scheduler) and keep the audit record.

## Key rotation

1. Generate a new key: `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
2. Update `API_KEY` in `.env` and `VITE_API_KEY` in `frontend/.env`.
3. Restart the API and rebuild/serve the frontend.
4. Invalidate old sessions (clients must use the new key).

## Common failures

| Symptom | Likely cause | Action |
| --- | --- | --- |
| API exits at startup | Missing `API_KEY` in production | Set the key |
| `degraded` health | Forensics/speaker init failed | Check logs for the traceback |
| 401 from frontend | `VITE_API_KEY` != `API_KEY` | Align the values |
| 413 uploads | File exceeds `MAX_FILE_SIZE` | Split the evidence or raise the limit |
| Valid audio rejected | Magic number mismatch | Check the extension and real codec |
| Slow first transcription | Whisper model download | Pre-warm once, keep the cache |
| Frontend build fails | TypeScript errors | `npm run build` locally |
| Rate-limited | Per-route limits | Wait or raise the limit |

## Incident response

1. Contain: stop the affected container/service, revoke the API key.
2. Preserve: copy logs, audit log, and the affected database before changes.
3. Assess: determine which personal information was exposed.
4. Notify: follow POPIA s22 (Information Regulator and data subjects).
5. Fix and rotate credentials.
6. Record a postmortem with timeline and follow-ups.

## Scaling notes

The API is stateless apart from process caches and SQLite. For multiple workers:
move rate limits and metrics to Redis/shared storage, use PostgreSQL
(`DATABASE_URL`), and mount shared media storage. Audio workloads are GPU-bound;
size concurrency to available VRAM.
