# Architecture

## Purpose

Die Waarheid ingests WhatsApp exports and voice notes, extracts forensic and
psychological signals, keeps speaker identity consistent across an investigation,
and produces reviewable reports. It is designed for a single investigator's
workstation first; the API and container allow a shared deployment.

## Runtime surfaces

| Surface | Entry point | Consumers |
| --- | --- | --- |
| Streamlit UI | `die_waarheid/app.py` + `die_waarheid/pages/` | Analysts |
| FastAPI | `die_waarheid/api_server.py` | React frontend, integrations |
| React dashboard | `frontend/src/` | Analysts on the web |

All three share the domain modules in `die_waarheid/src/`.

## Layers

```
UI (Streamlit pages, React pages)
        │
API boundary (api_server.py: auth, limits, upload validation)
        │
Orchestration (pipeline_processor, main_orchestrator, integration_orchestrator)
        │
Domain engines
  audio:      forensics, whisper_transcriber, diarization, background_audio,
              audio_separation, speaker_identification, gpu_manager
  text:       chat_parser, text_forensics, profiler, comparative_psychology,
              contradiction_timeline, timeline_reconstruction
  AI:         ai_analyzer (Gemini), free_ai_analyzer (local transformers)
  output:     visualizations, report_generator, mobitab_builder
        │
Platform services
  config, database (SQLAlchemy), cache (shelve), privacy, evidence_integrity,
  metrics, health, health_check, health_monitor, resilience, security,
  logging_config, performance
```

## Import conventions (important)

The codebase supports two import styles:

- Package style: `from die_waarheid.src.x import y` or, inside the package,
  `from .src.x import y`.
- Flat style: `from src.x import y` or `from config import X`, which requires
  `die_waarheid/` on `sys.path` (the Streamlit app and launcher set this up).

`api_server.py` tries package-relative imports first and falls back to flat
imports. New modules should prefer package-relative imports and avoid adding new
flat-only imports.

## Data flow

1. **Ingest** - chat exports are parsed into messages; audio is stored under
   `die_waarheid/data/audio/` and hashed for integrity.
2. **Transcribe** - Whisper (lazy-loaded) converts voice notes to text.
3. **Forensic analysis** - librosa extracts pitch, silence, intensity, MFCC and
   spectral features; a weighted score produces `stress_level`.
4. **Speaker identity** - voice fingerprints map samples to participants.
5. **Text/AI analysis** - pattern dictionaries plus Gemini or local models produce
   conversation, contradiction and profile outputs.
6. **Persist** - results go to SQLite/PostgreSQL via SQLAlchemy; query results are
   cached in process.
7. **Report** - `report_generator` renders Markdown/HTML/JSON.

## Storage

| Store | Default | Notes |
| --- | --- | --- |
| Relational DB | `data/temp/die_waarheid.db` | `DATABASE_URL` overrides |
| Speaker DB | `data/investigations.db` | Per-case participant data |
| Cache | `data/temp/` (shelve) | `ENABLE_CACHE` |
| Outputs | `data/output/` | Reports, Mobitabs, exports |
| Audit log | Configurable | Hash-chained JSONL via `src.privacy.AuditLog` |

## Configuration

`config.py` reads environment variables once at import and creates the required
data directories. `.env.example` is the authoritative list. Production mode
changes API startup behaviour (mandatory `API_KEY`, no wildcard CORS).

## Cross-cutting concerns

- **Security** - `src/security.py`, `api_server.py` middleware.
- **Observability** - `src/logging_config.py` (JSON logs + redaction),
  `src/metrics.py` (Prometheus text), `src/health*.py`.
- **Resilience** - `src/resilience.py` (circuit breaker, fallbacks).
- **Privacy** - `src/privacy.py` (classification, anonymisation, retention,
  audit chain).
- **Integrity** - `src/evidence_integrity.py` (SHA-256 manifests).

## Known structural debt

- `app.py` is a large UI module; domain logic should keep moving into `src/`.
- Three health modules (`health.py`, `health_check.py`, `health_monitor.py`)
  overlap and should eventually be consolidated.
- Two dependency files existed historically; `die_waarheid/requirements.txt` now
  delegates to the root file.
- Legacy tests under `tests/` and current unit tests under `die_waarheid/tests/`
  should be consolidated.
