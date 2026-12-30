# Privacy and POPIA Compliance Guide

> This is engineering guidance, not legal advice. A qualified South African privacy
> practitioner must review any real deployment.

## Why this matters

Die Waarheid processes **special personal information** under sections 26-27 of the
Protection of Personal Information Act (POPIA): voice recordings (biometric-adjacent),
private communications, and inferred health/emotional information. A breach or
unlawful retention is a serious legal and ethical exposure.

## Data categories

| Category | Examples | Classification |
| --- | --- | --- |
| Investigation media | voice notes, WhatsApp exports, media files | Special personal |
| Derived analysis | transcripts, stress scores, profiles, contradictions | Special personal |
| Participant data | names, usernames, phone numbers, voice fingerprints | Confidential |
| Audit/operational | audit log, metrics, request IDs | Internal |
| Configuration | `.env`, API keys | Secret |

`src/privacy.py` exposes `DataClassification` for these levels.

## Roles

- The **operator** who deploys the tool is usually the *responsible party* (POPIA s8).
- The tool vendor, if processing on behalf of a client, is an *operator* and needs a
  written operator agreement (s20-21).
- Register the deployment's Information Officer with the Information Regulator.

## Lawful basis and purpose

Obtain a documented basis before processing: consent of the data subject, a
statutory obligation, or the legitimate-interest/legal-claims grounds used in
litigation. Record the purpose (investigation, case ID, scope) and do not repurpose
the data.

## Retention

Retention is configurable through the environment and enforced by
`src.privacy.apply_retention`:

| Data | Variable | Default |
| --- | --- | --- |
| Temporary working files | `RETENTION_TEMP_HOURS` | 24 hours |
| Uploaded media | `RETENTION_UPLOADS_DAYS` | 30 days |
| Reports | `RETENTION_REPORTS_DAYS` | 365 days |
| Logs | `RETENTION_LOGS_DAYS` | 90 days |
| Audit log | `RETENTION_AUDIT_DAYS` | 2555 days (7 years) |

Delete or de-identify data when the case ends. Keep an audit record of destruction.

## Data subject rights (POPIA ss23-25)

Plan how you will handle **access, correction and deletion** requests. Practical
minimum:

1. A named Information Officer and contact.
2. A case register linking data to a lawful basis.
3. Export tooling: the stored messages, transcripts and reports for a case.
4. Deletion tooling: remove the case's files, database rows and caches, then record
   the deletion in the audit log.

## Auditor note

The hash-chained audit log (`src.privacy.AuditLog`) is append-only and tamper-evident,
which supports accountability (s19) and later forensic review. It is not a
replacement for a formal processing register.

## Security safeguards (s19)

- Restrict access with the API key, TLS via a reverse proxy, and OS-level controls.
- Encrypt the disk that stores `data/` and database files (BitLocker/LUKS).
- Do not commit investigation data; `.gitignore` blocks the known paths.
- Rotate credentials, and never log raw personal content (logging redacts keys).

## Breach notification (s22)

If personal information is compromised, notify the Information Regulator and the
affected data subjects **as soon as reasonably possible** after discovering it.
Record the facts, the unauthorized access, the measures taken, and whether the
information was encrypted.

## Cross-border transfers (s72)

Only transfer personal information outside South Africa when one of s72's grounds
applies (consent, contractual necessity, adequate protection, etc.). If you enable
Gemini (Google) or any remote AI, data leaves the machine; document the provider,
region, terms and the basis. The default `USE_FREE_AI=true` keeps processing local.

## Repository data handling

- `.env` files are ignored; only `.env.example` is tracked.
- `data/saved_analysis.parquet` was tracked in the initial commit and has been
  untracked. **It still exists in git history.** A history rewrite is required to
  remove it, and that is destructive - back up first and get explicit sign-off:

  ```bash
  # Example only; rewrite is a deliberate, destructive operation.
  git filter-repo --path data/saved_analysis.parquet --invert-paths
  git push --force-with-lease
  ```

- Never attach real case data to issues, PRs or the CI artifacts.

## Checklist before a production deployment

- [ ] Information Officer registered
- [ ] Lawful basis and purpose documented per case
- [ ] Operator agreement signed (if applicable)
- [ ] Retention values set and a scheduled purge configured
- [ ] Encryption at rest enabled
- [ ] Access key rotated and stored in a secret manager
- [ ] Remote AI disabled unless a s72 basis exists
- [ ] Breach response contact and escalation path defined
- [ ] Data subject request process and contact published
- [ ] Audit log location backed up and access-controlled
