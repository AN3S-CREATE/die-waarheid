# Testing

## Layout

| Path | Purpose | Runner |
| --- | --- | --- |
| `die_waarheid/tests/` | Unit tests for the current code (config, models, database, cache, parser, health, security, privacy, integrity, API) | pytest |
| `tests/` | Legacy integration tests (pipeline, AI analyzer, forensics) | pytest |
| `frontend/src/**/*.test.ts(x)` | Frontend unit tests (utilities, error boundary) | Vitest |

`pytest.ini` sets `testpaths = tests die_waarheid/tests` and
`importmode = importlib`, so a single `pytest` run collects both suites without
module-name collisions.

## Commands

```bash
# Everything (needs the full requirements installed for audio tests)
pytest

# Current unit suite only (works without torch/whisper if audio tests are excluded)
cd die_waarheid
python -m pytest tests/ -o addopts="" -q

# With coverage
python -m pytest tests/ --cov=src --cov=config --cov-report=term-missing

# Frontend
cd frontend
npm run test
npm run lint
npm run build
```

## Coverage policy

`pytest.ini` enforces `--cov-fail-under` as a **ratchet**. It is intentionally far
below the long-term 80% target because most domain modules still have no tests.
Rules:

1. The ratchet may only move up in a normal PR.
2. Any new module should ship with tests.
3. Lowering it requires a reviewed justification in the PR.

Current state and gaps are reported in the repository's production-readiness
report.

## Covered by the current unit suite

`config`, `models`, `database` (incl. query-cache invalidation), `cache`,
`chat_parser`, `health`, `security`, `privacy`, `evidence_integrity`,
`report_generator`, `resilience`, `performance`, `evidence_scoring`, `profiler`,
`mobitab_builder`, `forensics` (both suites) and the FastAPI surface in
`api_server` (auth, CORS, upload validation, metrics, health).

Not yet covered: `ai_analyzer`, `free_ai_analyzer`, `text_forensics`,
`expert_panel`, `pipeline_processor`, `speaker_identification`, `visualizations`,
the Streamlit pages and the remaining orchestration modules.

## Writing tests

- Prefer behavior over implementation: real temporary files and databases.
- Assert exact values where possible; avoid tautologies such as `assert x >= 0`
  on a literal.
- Use `tmp_path`, `monkeypatch` and fixtures from `die_waarheid/tests/conftest.py`.
- Mock only external boundaries (Whisper, Gemini, network, GPU).
- Name tests after the behavior they protect.

## CI

`.github/workflows/ci-cd.yml` runs the Python matrix (3.10-3.12), frontend lint,
tests and build, Bandit, pip-audit and the Dockerfile build. `CI Health` is the
aggregate required check. See [ci.md](ci.md).
