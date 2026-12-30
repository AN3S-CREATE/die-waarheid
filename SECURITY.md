# Security Policy

## Supported versions

The project is pre-1.0: security fixes land on `main` and are shipped in the next
release. Use the latest commit on `main`.

## Reporting a vulnerability

Do **not** open a public issue. Report privately:

- Email: support@an3s-workspace.com
- Or use GitHub's private vulnerability reporting on the repository.

Include affected version/commit, reproduction steps, impact, and any proof of
concept. We aim to acknowledge within 3 business days and to provide a
remediation timeline after triage.

## Threat model

The primary assets are investigation audio, chat exports, transcripts, speaker
profiles and generated reports - special personal information under POPIA. The
expected deployment is a trusted analyst workstation or a small private server.

In scope:

- Remote unauthenticated attackers hitting the FastAPI/Streamlit surfaces.
- Malicious uploads (path traversal, oversized payloads, spoofed file types,
  embedded script content).
- Credential leakage through logs, git history or the frontend bundle.
- Accidental disclosure through committed data files or shared reports.

Out of scope: an attacker with local administrator access to the workstation or
physical access to the device.

## Implemented controls

| Area | Control |
| --- | --- |
| Authentication | Bearer API key, constant-time comparison, 401 + `WWW-Authenticate` |
| Authorization | All analysis/data endpoints require the key; only `/` and `/api/health` are public |
| Transport/CORS | Origin allow-list, no credentials, explicit methods/headers; wildcard rejected in production |
| Input | Streamed uploads, 500 MB hard limit, extension allow-list, magic-number checks, bounded text sanitisation |
| Scraping/XSS | Security headers (CSP, nosniff, frame deny, referrer policy, permissions policy), no raw user HTML rendering |
| DoS | Per-route rate limits plus bounded in-memory buckets |
| Secrets | `.env` ignored, no secrets committed, API keys redacted from logs, frontend key is intentionally public (browser bundle) |
| Container | Multi-stage build, non-root user, no secrets baked in |
| Supply chain | CI runs Bandit and pip-audit; `requirements.lock` pins the Docker dependency set |
| Logging | Credential redaction, no raw user input in security events |

## Key handling

- `API_KEY` is required in production; a missing key aborts startup.
- In development an ephemeral key is generated but **not printed**.
- The `VITE_API_KEY` visible in the browser is not a secret by definition; treat it
  as an access token and rotate it if the frontend bundle is shared.
- Rotate `API_KEY`, `GEMINI_API_KEY` and `PSEUDONYM_SALT` if a device is lost.

## Known gaps

- No user accounts or per-user authorization: one shared key per deployment.
- Rate limiting and metrics are per process (use Redis + per-worker scraping for
  horizontal scaling).
- No TLS termination in the app; deploy behind a reverse proxy for HTTPS.
- Dependency audit is informational until the legacy pins are remediated.
