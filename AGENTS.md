# AGENTS.md

## Cursor Cloud specific instructions

Project "Die Waarheid": a forensic WhatsApp/audio analysis platform. Three dev services:

| Service | Port | Dev command (from repo root) | Notes |
| --- | --- | --- | --- |
| FastAPI backend | 8000 | `cd die_waarheid && ../venv/bin/python -m uvicorn api_server:app --host 0.0.0.0 --port 8000` | Must run from `die_waarheid/` (see caveat) |
| React frontend | 3000 | cd frontend && npm run dev | Vite dev server is on **3000** (per vite.config.ts); it proxies `/api` to the FastAPI backend on 8000. |
| Streamlit UI | 8501 | `./venv/bin/python -m streamlit run die_waarheid/app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true` | Primary in-process UI |

Python deps live in a repo-local virtualenv at `./venv` (gitignored, persisted in the VM snapshot). Always invoke Python via `./venv/bin/python`.

### Non-obvious caveats

- **Run the backend from `die_waarheid/`.** `api_server.py` uses top-level `from src...` / `from config...` imports, so `uvicorn die_waarheid.api_server:app` from the repo root fails. Run `uvicorn api_server:app` with cwd = `die_waarheid/` (the unified `die_waarheid/launcher.py` is unreliable for this reason).
- **`setuptools` must be `<81`.** setuptools 81+ removed `pkg_resources`, which `librosa`/`audioread` import at audio-load time. The update script pins `setuptools<81` last.
- **`.env` files are required and not committed** (gitignored). Three copies are used: repo-root `.env`, `die_waarheid/.env` (same content), and `frontend/.env`. `frontend/.env` `VITE_API_KEY` MUST equal the backend `API_KEY`, and `VITE_API_URL` must point to `http://localhost:8000`. If `.env` is missing, recreate from `.env.example` and generate an `API_KEY` (`python -c "import secrets;print(secrets.token_urlsafe(32))"`).
- **CPU-only by default.** No GPU in this environment; keep `USE_GPU=false` and `WHISPER_MODEL_SIZE=tiny` in `.env` for fast transcription. The tiny Whisper model downloads on first `/api/transcribe` call.
- **pyannote diarization is disabled** (incompatible with current `huggingface-hub`); the code logs "Pyannote not available" and falls back to energy-based diarization. This is expected and non-fatal. pyannote is no longer a required dependency.
- **Upload validation is extension + magic-number based.** `src/security.py` skips script scanning for binary media types (compressed audio naturally contains script-like bytes) and validates container signatures instead. Unsupported extensions and size overruns are rejected before decoding.

### Known pre-existing issues (NOT environment problems — do not "fix" as setup)

- The legacy integration tests under `tests/` need the full ML stack (Whisper, torch, Gemini SDK) installed; one `test_ai_analyzer` case is environment-dependent when `google-generativeai` is absent.
- Coverage is low (a 15% ratchet in `pytest.ini`), so the 80% long-term target is not met yet. Raise the ratchet as suites grow; never lower it without review.
- Speaker diarization falls back to energy-based segmentation because pyannote is disabled.

### Lint / test commands

- Backend lint (CI critical subset): `flake8 die_waarheid --select=E9,F63,F7,F82` (CI also uses `black`/`isort`/`mypy`; install on demand).
- Frontend lint and tests: `cd frontend && npm run lint && npm test`.
- Tests: `pytest` (collects `tests/` and `die_waarheid/tests/`).

### Verified hello-world

Speech WAV → React Transcribe page (English, Tiny) → FastAPI `/api/transcribe` → Whisper returned `"forensic analysis system online."` end-to-end on CPU.
