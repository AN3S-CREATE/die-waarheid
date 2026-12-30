<div align="center">

<img src="assets/readme/hero.png" alt="AN3S hero for Die Waarheid: the neon AN3S wordmark over a deep-space starfield, with the project name Die Waarheid and the line 'Forensic intelligence for WhatsApp and voice, Afrikaans first'." width="100%" />

</div>

# Die Waarheid

**Forensic WhatsApp and voice-note analysis for investigators. Afrikaans first, local first.**

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#technology">Technology</a> ·
  <a href="#experience">Experience</a> ·
  <a href="#engineering-health">Engineering health</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#an3s">AN3S</a>
</p>

> **Decision support, not evidence.** Stress, toxicity and trust scores are heuristics that must be reviewed by a qualified expert before any legal use. See [Security and privacy](#security-and-privacy) and the legal notice at the end of this file.

## Overview

Die Waarheid is a local-first forensic analysis platform. It combines audio forensics, WhatsApp export parsing, speaker identification, psychological text analysis and report generation behind three interfaces:

| Surface | Stack | Entry point |
| --- | --- | --- |
| Streamlit analyst UI | Streamlit 1.58 | `die_waarheid/app.py` |
| FastAPI backend | FastAPI 0.137 | `die_waarheid/api_server.py` |
| React dashboard | React 19 + TypeScript + Vite | `frontend/src/` |

It is designed for a single investigator's workstation first; the API and container allow a shared deployment. Afrikaans is a first-class input language, not a translation afterthought.

**Who it is for.** Investigators, attorneys, forensic analysts and researchers working with Afrikaans-language evidence on a machine they control.

**What local-first means.** The default AI path is local Hugging Face models (`USE_FREE_AI=true`). Content leaves the machine only when a remote provider (Gemini) is explicitly configured, or when the operator uploads it elsewhere.

**Scope.** Voice notes, WhatsApp exports, speaker profiles, derived transcripts and reports, plus the retention, anonymisation and audit tooling needed to handle them responsibly. It is not a courtroom authority and does not replace an expert.

## Capabilities

| Capability | What it does | Evidence |
| --- | --- | --- |
| Audio forensics | Pitch volatility, silence ratio, intensity, MFCC variance, zero-crossing rate, spectral centroid and a composite stress indicator | `die_waarheid/src/forensics.py` |
| Transcription | Whisper voice-note to text, with Afrikaans-aware handling | `die_waarheid/src/whisper_transcriber.py`, `die_waarheid/src/afrikaans_audio.py` |
| Chat analysis | WhatsApp export parsing, sender statistics, timeline reconstruction, contradiction and pattern detection | `die_waarheid/src/chat_parser.py`, `die_waarheid/src/text_forensics.py`, `die_waarheid/src/contradiction_timeline.py` |
| Speaker identity | Voice fingerprints and participant tracking across changed usernames | `die_waarheid/src/speaker_identification.py` |
| AI-assisted analysis | Local Hugging Face models by default; Google Gemini when a key is configured | `die_waarheid/src/free_ai_analyzer.py`, `die_waarheid/src/ai_analyzer.py` |
| Evidence integrity | SHA-256 manifests and hash-chained audit logs | `die_waarheid/src/evidence_integrity.py`, `die_waarheid/src/privacy.py` |
| Reports | Markdown, HTML and JSON exports with a legal disclaimer | `die_waarheid/src/report_generator.py` |
| Security | Bearer authentication, rate limiting, CORS allow-listing, upload validation, security headers, non-root container | `die_waarheid/src/security.py`, `die_waarheid/api_server.py` |

**Status of each capability.** The core analysis paths above are implemented. Two areas are deliberately marked as partial: forensic scores are uncalibrated heuristics, and speaker diarization is disabled by default because of dependency conflicts (energy-based segmentation is the fallback). Chat analysis of WhatsApp text exports is available in all three surfaces (Streamlit, API and the React dashboard); voice-note integration into chat timelines remains future work.

## Architecture

```mermaid
flowchart TB
    S["Streamlit analyst UI<br/>app.py + pages/"]
    R["React dashboard<br/>frontend/src"]
    A["FastAPI boundary<br/>api_server.py, auth, limits, uploads"]
    O["Orchestration<br/>pipeline_processor, main_orchestrator"]
    subgraph D["Domain engines"]
        AU["Audio<br/>forensics, Whisper, speakers"]
        TX["Text<br/>chat parser, text forensics, profiling"]
        AI["AI<br/>Gemini, local transformers"]
        OUT["Output<br/>reports, visualisations"]
    end
    subgraph P["Platform services"]
        PL["config, database, cache, privacy<br/>integrity, metrics, health, security"]
    end
    S --> O
    R --> A
    A --> O
    O --> AU
    O --> TX
    O --> AI
    O --> OUT
    AU --> PL
    TX --> PL
    AI --> PL
    OUT --> PL
```

All three surfaces share the domain modules in `die_waarheid/src/`. The full component map lives in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Data flow

1. **Ingest** - chat exports are parsed into messages; audio is stored under `die_waarheid/data/audio/` and hashed for integrity.
2. **Transcribe** - Whisper (lazy-loaded) converts voice notes to text.
3. **Forensic analysis** - librosa extracts pitch, silence, intensity, MFCC and spectral features; a weighted score produces `stress_level`.
4. **Speaker identity** - voice fingerprints map samples to participants.
5. **Text and AI analysis** - pattern dictionaries plus Gemini or local models produce conversation, contradiction and profile outputs.
6. **Persist** - results go to SQLite or PostgreSQL through SQLAlchemy; query results are cached in process.
7. **Report** - `report_generator` renders Markdown, HTML or JSON.

### Import conventions

The codebase supports two import styles:

- **Package style:** `from die_waarheid.src.x import y` or, inside the package, `from .src.x import y`.
- **Flat style:** `from src.x import y` or `from config import X`, which requires `die_waarheid/` on `sys.path` (the Streamlit app and launcher set this up).

`api_server.py` tries package-relative imports first and falls back to flat imports. New modules should prefer package-relative imports and avoid adding new flat-only imports.

### Repository map

```text
die-waarheid/
├── die_waarheid/
│   ├── app.py                # Streamlit analyst UI
│   ├── api_server.py         # FastAPI backend
│   ├── launcher.py           # Starts all services
│   ├── config.py             # Central configuration
│   ├── src/                  # 52 domain modules (audio, text, AI, storage, security)
│   ├── pages/                # Extra Streamlit pages
│   └── tests/                # Unit tests
├── tests/                    # Legacy/integration tests
├── frontend/                 # React 19 + TypeScript + Vite
├── docs/                     # Architecture, privacy, testing, CI and operations docs
├── assets/                   # AN3S brand, README graphics, UI captures
├── scripts/                  # Operational helpers (retention purge)
├── requirements.txt          # Canonical Python dependencies
├── requirements.lock         # Universal resolved lock for the Docker image
└── .github/workflows/ci-cd.yml
```

## Technology

| Layer | Stack | Version |
| --- | --- | --- |
| Core language | Python | 3.11 recommended; CI validates 3.10, 3.11 and 3.12 |
| API | FastAPI + Uvicorn | 0.137.1 / 0.32.0 |
| Analyst UI | Streamlit | 1.58.0 |
| Frontend | React + TypeScript | 19.2 / 5.9 |
| Build | Vite (rolldown) | 7.2.5 |
| Styling | Tailwind CSS | 4.1 |
| Data | pandas · NumPy · SQLAlchemy | 2.2.2 · 1.26.4 · 2.0.36 |
| Audio | librosa · soundfile · pydub | 0.10.1 · 0.12.1 · 0.25.1 |
| Speech | openai-whisper | 20250625 |
| ML | PyTorch · Transformers | 2.11.0 · ≥4.35 |
| AI providers | google-generativeai · local Hugging Face | 0.8.3 |
| Storage | SQLite by default; PostgreSQL and Redis profiles in Docker Compose | - |
| Container | Docker + Compose, non-root production image | - |
| CI | GitHub Actions: Python matrix, frontend lint/test/build, Bandit, pip-audit, Dockerfile | `.github/workflows/ci-cd.yml` |

## Experience

The React dashboard is the visual face of the platform. Every capture below comes from the running app, not a mock.

### Investigation home

![Die Waarheid home screen with a sidebar, system status cards and four analysis entry points](assets/screenshots/home-desktop.png)

### Transcription workflow

![Audio transcription screen with file upload, Afrikaans language selection and Whisper model size](assets/screenshots/transcribe-desktop.png)

### Investigation dashboard

![Investigation dashboard with voice-note, stress-alert, high-stress and contradiction counters plus an upload panel](assets/screenshots/dashboard-desktop.png)

### API surface

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Service identity and security mode |
| GET | `/api/health` | Component health; 200 healthy, 503 degraded |
| GET | `/api/metrics` | Prometheus text metrics (authenticated) |
| GET | `/api/metrics/summary` | JSON metrics snapshot (authenticated) |
| GET | `/api/security/status` | Security system report (authenticated) |
| GET | `/api/gpu/status` | GPU availability and performance (authenticated) |
| POST | `/api/transcribe` | Transcribe an uploaded audio file |
| POST | `/api/analyze` | Analyse an uploaded file |
| POST | `/api/chat/analyze` | Parse a WhatsApp export (.txt) into metadata, statistics and a message preview |
| GET | `/api/speakers` | Current speaker profile |
| POST | `/api/speakers/initialize` | Initialise the investigation's participants |
| POST | `/api/speakers/train` | Train speaker fingerprints from samples |
| GET | `/api/files/count` | Count stored audio files |

Swagger UI is available at `http://localhost:8000/docs` when the API runs.

<details>
<summary><strong>More surfaces: speaker training, audio analysis, chat analysis, mobile</strong></summary>

| Speaker training | Audio analysis |
| --- | --- |
| ![Speaker training screen for naming two participants](assets/screenshots/speaker-training-desktop.png) | ![Audio analysis upload screen](assets/screenshots/audio-analysis-desktop.png) |

| Chat analysis | Home at 390 px |
| --- | --- |
| ![Chat analysis page](assets/screenshots/chat-analysis-desktop.png) | ![Mobile capture showing the sidebar overflowing the viewport](assets/screenshots/home-mobile.png) |

The 390 px capture is kept as evidence of the earlier desktop-first layout; the sidebar now stacks above the content and the navigation scrolls horizontally on small screens.

</details>

## Workflow

From evidence to a reviewable report:

```mermaid
flowchart LR
    I["Ingest<br/>WhatsApp export, voice notes"] --> H["Hash and store<br/>SHA-256 manifest"]
    H --> T["Transcribe<br/>Whisper"]
    T --> F["Forensic analysis<br/>audio and text"]
    F --> S["Speaker identity<br/>voice fingerprints"]
    S --> A["AI-assisted review<br/>local first, Gemini optional"]
    A --> P["Persist<br/>SQLAlchemy"]
    P --> R["Report<br/>Markdown, HTML, JSON"]
    R --> L["Audit<br/>hash-chained log"]
```

| Input | Processing | Output |
| --- | --- | --- |
| WhatsApp export | Parse, reconstruct timeline, detect contradictions and patterns | Sender statistics, timeline, contradiction view, profile |
| Voice notes | Transcribe, extract forensic features, match speakers | Transcript, stress indicators with interpretation notes, speaker links |
| Case dataset | Persist, analyse, render | Markdown, HTML or JSON report plus an audit entry |

## Engineering health

**Current self-assessment: 73/100.** The [production readiness report](docs/PRODUCTION_READINESS_REPORT.md) (2026-12-22) is deliberately not a badge: it records what is strong and what still blocks a 100/100 production claim.

### Verification ledger

| Check | Result |
| --- | --- |
| `cd frontend && npm run lint` | **Pass** |
| `cd frontend && npm run build` | **Pass** - 1712 modules, 304 kB JS (93 kB gzip), 22 kB CSS |
| `cd frontend && npm test` | **Blocked here** - the Vitest worker times out in this environment (both forks and threads pools) |
| Python test suite | **Not re-run here** - the local virtualenv has no installed dependencies; the readiness report's last recorded run was 203 passed at 19.09% coverage |
| `docker compose config` | **Pass** |
| UI captures | **Pass** - six React routes and one 390 px view captured from the running dev server |

### Strengths

- Layered architecture with a documented boundary between surfaces, orchestration, domain engines and platform services.
- Real security controls, not claims: bearer auth with constant-time comparison, per-route limits, streamed uploads, magic-number checks, CORS allow-listing, security headers and a non-root image.
- Privacy engineering for POPIA: classification, anonymisation, keyed pseudonymisation, retention policy, purge engine and a hash-chained audit log.
- Honest forensic labelling: stress output carries an interpretation block stating it is not a deception or guilt measure.
- Reproducible dependencies through `requirements.txt` plus a universal `requirements.lock` for Docker.

### Risks and limitations

| Risk | Evidence | Priority |
| --- | --- | --- |
| Forensic scores are uncalibrated heuristics | `src/forensics.py`; readiness report, domain quality | High - legal and scientific |
| Coverage is 19%, far from the 80% target | `pytest.ini` ratchet at 15; readiness report | High |
| `data/saved_analysis.parquet` remains in git history | [docs/PRIVACY.md](docs/PRIVACY.md) | High - requires an authorised history rewrite |
| POPIA duties at deployment are incomplete | Legal review, Information Officer, encryption at rest, data-subject process | High - operator responsibility |
| Rate limits, metrics and caches are per process | `SECURITY.md`, `docs/RUNBOOK.md` | Medium - multi-worker deployments need Redis |
| React layout is desktop-first (sidebar now stacks on small screens) | 390 px capture above predates the responsive fix | Low |
| Chat Analysis covers WhatsApp text exports only | `frontend/src/pages/ChatAnalysis.tsx`, `die_waarheid/api_server.py` | Low |
| Speaker diarization disabled | Dependency conflict with current huggingface-hub | Medium - energy fallback only |
| Advisory lint debt (253 findings) | Readiness report | Low |
| Docker image not built in this session | Full ML dependency build not attempted; `docker compose config` passes | Unverified here |

### Performance

- Whisper models, analysis results and database queries are cached.
- The API streams uploads to disk instead of buffering them in memory.
- Heavy audio work runs in worker threads with timeouts.
- SQLite is the default; PostgreSQL and Redis profiles are available in `docker-compose.yml` for larger deployments.

### Security and privacy

Security controls currently implemented:

- Bearer-token authentication with constant-time comparison.
- Per-route rate limits and bounded in-memory buckets.
- Streamed uploads with a hard size limit and magic-number checks.
- Security headers, restricted CORS, request IDs and generic error responses.
- Secrets redacted from logs; `.env` files are git-ignored.

The full policy and the vulnerability-reporting process are in [SECURITY.md](SECURITY.md). The threat model treats investigation media, transcripts, speaker profiles and reports as special personal information under POPIA.

This platform processes special personal information (voice, health-adjacent inferences, private communications). The repository ships retention, anonymisation and audit-log utilities plus a POPIA compliance guide: [docs/PRIVACY.md](docs/PRIVACY.md). Do not commit investigation data. The `.gitignore` blocks the known data paths, and `data/saved_analysis.parquet` has been untracked. Purging it from history requires a deliberate, destructive rewrite with owner sign-off.

## Development status

**Implemented and exercised**

- FastAPI service with 12 routes, bearer auth, rate limiting, upload validation and component health.
- Streamlit analyst UI and a React dashboard with six routes.
- WhatsApp parsing, audio forensics, Whisper transcription, speaker training and report generation.
- SHA-256 evidence manifests, POPIA retention and purge tooling, hash-chained audit log.
- Docker Compose for Streamlit and the API; the production profile adds PostgreSQL, Redis and Nginx.
- Python unit suite, frontend lint and build, CI matrix, Bandit and pip-audit.

**Experimental or partial**

- Forensic stress, toxicity and trust scores: heuristic, uncalibrated, not validated for legal use.
- React Chat Analysis: WhatsApp text exports only; media and voice notes are not yet merged into the chat timeline.
- Speaker diarization: disabled by default; energy-based segmentation is the fallback.
- React layout: desktop-first; the sidebar overflows at 390 px.

**Documented plans**

- Raise coverage from 19% toward 80% (the `pytest.ini` ratchet).
- Calibrate forensic scores and publish uncertainty.
- Complete POPIA legal review, enable disk encryption, and decide on the history purge.
- Move rate limits and metrics to Redis for multi-worker deployments.
- Burn down advisory lint debt and consolidate the two test trees.

The historical [STATUS_REPORT.md](STATUS_REPORT.md) snapshot predates this assessment and should not be read as current.

## Getting started

### Requirements

- Python **3.11** (CI validates 3.10, 3.11 and 3.12)
- Node.js **20.19+ or 22.12+** for the React frontend (CI uses Node 24)
- 8 GB RAM minimum, 16 GB recommended
- Optional CUDA-capable GPU
- `ffmpeg` on `PATH` for audio decoding

### Install

```bash
git clone https://github.com/AN3S-CREATE/die-waarheid.git
cd die-waarheid

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cd frontend && npm ci && cd ..

cp .env.example .env
# Edit .env: set API_KEY and (optionally) GEMINI_API_KEY
```

Generate a strong API key:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

`frontend/.env` must contain the same key:

```bash
VITE_API_URL=http://localhost:8000
VITE_API_KEY=<same value as API_KEY>
```

### Configure

All settings are environment variables; `.env.example` documents every option. The most important ones:

```bash
GEMINI_API_KEY=            # Optional; local free AI is used when absent
API_KEY=                   # Required in production (bearer token)
ENVIRONMENT=development    # development | staging | production
USE_FREE_AI=true           # Local Hugging Face models instead of Gemini
WHISPER_MODEL_SIZE=small
DATABASE_URL=sqlite:///./die_waarheid.db
ALLOWED_ORIGINS=http://localhost:3000,http://localhost:5173
MAX_FILE_SIZE=524288000
LOG_LEVEL=INFO
STRUCTURED_LOGGING=false    # true for JSON log lines
```

In production (`ENVIRONMENT=production`), the API refuses to start without `API_KEY`, rejects wildcard CORS origins, and never generates an ephemeral key.

### Run

Unified launcher for all three services:

```bash
python die_waarheid/launcher.py
```

Or individually:

```bash
# API on :8000 (must run from die_waarheid/ because the module uses flat imports)
cd die_waarheid && python -m uvicorn api_server:app --port 8000

# Streamlit on :8501
python -m streamlit run die_waarheid/app.py --server.port 8501

# React dev server on :3000 (proxies /api to :8000)
cd frontend && npm run dev
```

Running the API from `die_waarheid/` is the reliable path; see [AGENTS.md](AGENTS.md) for the import caveat.

| Service | URL |
| --- | --- |
| Streamlit UI | http://localhost:8501 |
| API docs (Swagger) | http://localhost:8000/docs |
| React frontend | http://localhost:3000 |

### Test

```bash
# Python: both suites (tests/ and die_waarheid/tests/)
pytest

# Frontend
cd frontend && npm test
```

The Python coverage gate is a ratchet (`--cov-fail-under` in `pytest.ini`); raise it as suites grow. See [docs/TESTING.md](docs/TESTING.md).

### Docker

```bash
docker compose up --build          # Streamlit :8501 and API :8000
docker build -t die-waarheid .     # Reproducible install from requirements.lock
```

The production image runs as a non-root user. See [docs/RUNBOOK.md](docs/RUNBOOK.md) for operational procedures, retention, key rotation, backup and incident response.

## Development and contributing

- Contribution guide: [die_waarheid/CONTRIBUTING.md](die_waarheid/CONTRIBUTING.md)
- CI contract: [docs/ci.md](docs/ci.md)
- Testing policy: [docs/TESTING.md](docs/TESTING.md)
- Architecture decisions: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Operations: [docs/RUNBOOK.md](docs/RUNBOOK.md)

Keep new modules on package-relative imports, add tests with new modules, and do not lower the coverage ratchet without a reviewed justification. Run `black`, `isort`, the flake8 critical subset, `mypy` on the typed core, `pytest`, and the frontend lint/test/build before opening a pull request.

## Brand integration

This README is the only place the AN3S design system is applied. The hero was rendered from the official AN3S components (`Starfield`, `GradientText`, `Eyebrow`, `Statement`, `Highlight`) and tokens, and the wordmark in [assets/brand/](assets/brand/) is the official SVG, unmodified.

The application itself does **not** consume AN3S tokens or components: the Streamlit and React interfaces use their own styling. Branding here is documentation-level, not a product redesign.

## Impact, licence and ownership

**Impact.** Local processing keeps sensitive evidence on the investigator's machine by default. Afrikaans-first handling serves a real gap in forensic tooling. The POPIA tooling gives deployments a lawful-handling starting point rather than a compliance claim.

**Licence.** MIT for the project code - see [die_waarheid/LICENSE](die_waarheid/LICENSE).

**Ownership and marks.** The AN3S name, wordmark and design tokens are brand assets of AN3S and Andries Liebenberg. They are not licensed under the project's MIT licence: reuse the code under MIT, but do not reuse the marks as your own.

**Status.** Pre-1.0 per [SECURITY.md](SECURITY.md). Treat any "production ready" language in historical reports as superseded.

---

## AN3S

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/an3s-wordmark.svg" />
  <img src="assets/brand/an3s-wordmark-on-space.png" alt="AN3S" width="320" />
</picture>

**Fueling growth at the intersection of strategy, chaos, and experimental tech.**

Strategic Development & Growth Advisor for Intelligent Businesses · Est. 2003

[GitHub](https://github.com/AN3S-CREATE) · [AN3S Design System](https://github.com/AN3S-CREATE/an3s-design-system)

</div>

---

**Legal notice:** This application is provided for forensic analysis support. All findings must be verified by qualified professionals. Users are responsible for lawful use and for compliance with applicable privacy legislation.

**Privacy:** data is processed locally. Content leaves the machine only when a remote AI provider (Gemini) is explicitly configured, or when the operator uploads it elsewhere.
