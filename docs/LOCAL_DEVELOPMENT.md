# Local Development Guide

How to run Die Waarheid on a developer workstation. Verified on Windows 11
(PowerShell 7) with Python 3.11.18 and Node.js 26; the commands for
Linux/macOS are noted where they differ.

## 1. Project overview

Die Waarheid is a forensic WhatsApp and voice-note analysis platform with
three interfaces over one Python domain layer:

| Surface | Stack | Entry point | Port |
| --- | --- | --- | --- |
| FastAPI backend | FastAPI 0.137 + Uvicorn | `die_waarheid/api_server.py` | 8000 |
| React dashboard | React 19 + TypeScript + Vite (rolldown) | `frontend/src/` | 3000 |
| Streamlit analyst UI | Streamlit 1.58 | `die_waarheid/app.py` | 8501 |

Storage is SQLite by default (`die_waarheid.db`); Docker Compose profiles add
PostgreSQL, Redis and Nginx for larger deployments.

## 2. Required runtimes and tools

| Tool | Version used here | Notes |
| --- | --- | --- |
| Python | 3.11.18 | 3.11 recommended; CI validates 3.10, 3.11 and 3.12. Python 3.13+ is not supported by the pinned dependencies. |
| uv | 0.14+ | Environment and package installer used for the backend venv. |
| Node.js | 26.15 (local) / 24 (CI) | npm is the package manager; the committed lockfile is `frontend/package-lock.json`. |
| npm | 11.x | |
| Docker | optional | Only needed for the container/Compose workflow. |
| ffmpeg | optional | Needed for some audio formats (Docker image installs it). |

## 3. Backend environment

The project-local virtual environment lives in `.venv/` (git-ignored).

```powershell
# Recreate the environment if needed (Python 3.11)
uv venv --python 3.11 .venv

# Activate
.\.venv\Scripts\Activate.ps1          # PowerShell
.venv\Scripts\activate.bat           # cmd
source .venv/bin/activate            # Linux/macOS

# Install app, test and CI tooling dependencies
uv pip install -r requirements.txt -r test-requirements.txt -r requirements-ci.txt

# The repo docs require setuptools < 81 (81 removed pkg_resources, used by
# librosa/audioread at audio-load time)
uv pip install "setuptools<81"
```

`requirements.lock` is the universal resolution used by the Docker image; keep
it in sync with `requirements.txt` when dependencies change
(`uv pip compile requirements.txt --universal --python-version 3.11 -o requirements.lock`).

## 4. Environment configuration

Three `.env` files are expected and are all git-ignored:

| File | Consumed by |
| --- | --- |
| `.env` (repo root) | backend/scripts started from the repo root |
| `die_waarheid/.env` | backend started from `die_waarheid/` |
| `frontend/.env` | Vite dev server |

Start from `.env.example` and generate a local API key:

```powershell
Copy-Item .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Set `API_KEY` in the backend `.env` files and the same value as
`VITE_API_KEY` in `frontend/.env`:

```
VITE_API_URL=http://localhost:8000
VITE_API_KEY=<same value as API_KEY>
```

Useful local defaults: `USE_FREE_AI=true` (local models, no cloud key),
`USE_GPU=false` on CPU-only machines, `WHISPER_MODEL_SIZE=tiny` for fast
transcription. `GEMINI_API_KEY` is only needed when `USE_FREE_AI=false`.
Never commit real `.env` files or keys.

## 5. Running the services

```powershell
# FastAPI backend - must run from die_waarheid/ (flat imports)
cd die_waarheid
..\.venv\Scripts\python.exe -m uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload

# React frontend (separate terminal)
cd frontend
npm run dev          # http://localhost:3000, proxies /api to :8000

# Streamlit UI (separate terminal, from repo root)
.venv\Scripts\python.exe -m streamlit run die_waarheid/app.py --server.port=8501
```

Health checks:

```powershell
curl.exe http://127.0.0.1:8000/api/health   # {"status":"healthy",...}
curl.exe http://127.0.0.1:8501/_stcore/health
```

The first backend start after a fresh install takes 30 seconds or more while
heavy ML modules import; it is not hung.

## 6. Build and test commands

```powershell
# Backend
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m flake8 die_waarheid --select=E9,F63,F7,F82 --show-source --statistics
.venv\Scripts\python.exe -m black --check die_waarheid
.venv\Scripts\python.exe -m isort --check-only die_waarheid
.venv\Scripts\python.exe -m mypy die_waarheid/config.py die_waarheid/src/models.py die_waarheid/src/chat_parser.py die_waarheid/src/evidence_scoring.py die_waarheid/src/risk_escalation_matrix.py --ignore-missing-imports --disable-error-code=import-untyped --no-incremental

# Frontend
cd frontend
npm run lint
npm test               # see workaround below
npm run build
```

Git hooks are installed (`pre-commit` lives in the venv); run them manually with:

```powershell
.venv\Scripts\pre-commit.exe run --all-files
```

### Vitest on this machine

Vitest's default `forks` pool times out on some Windows machines
(`Timeout waiting for worker to respond` - a hardcoded 60 s worker-start
timeout in Vitest, not configurable). The project therefore configures
`pool: 'threads'` with `singleThread` in `vite.config.ts` and the `npm test`
script passes `--pool=threads`. Worker startup is still slow here because of
Windows Defender scanning; if it times out under heavy load, retry on an idle
machine, or add the repository to Defender exclusions (admin required).

### Slow first import

On this machine a cold `import src.pipeline_processor` took about 22 minutes,
almost all of it inside imports rather than project code:

| Import | Cold time |
| --- | --- |
| `transformers` | ~8 min |
| `torch` | ~6 min |
| `sklearn` | ~2.6 min |
| `numba` | ~16 s |

This is Windows Defender scanning the thousands of files in `.venv` plus the
CPU-only torch build - not a hang and not a repository defect. pytest will
therefore spend a long time in collection before the first test runs; let it
finish instead of killing it. To confirm what is still loading, run with
`python -X importtime -c "import src.pipeline_processor"` (from the repo root
with `die_waarheid` on `sys.path`). Adding the repository and `.venv` to
Windows Defender exclusions (requires administrator rights) removes most of
the cost.

## 7. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'config'` | Start the backend from `die_waarheid/`, not the repo root. |
| `import librosa` fails on audio load | `setuptools>=81` removed `pkg_resources`; install `setuptools<81`. |
| `Pyannote not available - using energy-based diarization` | Expected: diarization is disabled due to dependency conflicts; energy-based fallback is used. |
| Vitest worker timeout | Use `--pool=threads` (see above). |
| `.env` values ignored | The backend loads `.env` from the current working directory; run from the directory that contains the right `.env`. |
| Port already in use | `netstat -ano | findstr :8000` then stop the process. |

## 8. Known limitations

- Speaker diarization is disabled; energy-based segmentation is the fallback.
- Forensic stress/toxicity scores are uncalibrated heuristics, not evidence.
- The React Chat Analysis page handles WhatsApp text exports only (no media/voice-note timeline yet).
- The React layout is desktop-first (sidebar overflows at 390 px).
- No GPU is required; `torch` installs the CPU build on this machine.

## 9. Verified status (2026-12-22, Windows 11)

| Check | Result |
| --- | --- |
| Backend imports (fastapi, uvicorn, streamlit, pandas, numpy, torch 2.11.0+cpu, librosa, spacy, whisper) | Pass |
| `flake8` CI-critical subset (E9,F63,F7,F82) | Pass - 0 issues |
| `black --check` / `isort --check-only` | Pass - 75 files unchanged |
| `mypy` typed-core boundary | Pass - no issues in 5 files |
| `pytest` | **233 passed**, 21.89% coverage (15% ratchet satisfied) |
| `npm run lint` | Pass |
| `npm run build` | Pass - 1712 modules, 304 kB JS |
| `npx vitest run --pool=threads` | Pass - 6 tests |
| FastAPI `/api/health` | HTTP 200 healthy |
| Streamlit `/_stcore/health` | HTTP 200 `ok` |
| `docker compose config` | Pass |

Note: the first full pytest run took ~14 minutes because of the cold ML imports
described above; this is expected on this machine, not a failure.

