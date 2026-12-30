"""Unit tests for POPIA-oriented privacy utilities."""

import json
from datetime import timedelta
from pathlib import Path

import pytest
from src.privacy import (
    AuditLog,
    DataClassification,
    RetentionPolicy,
    anonymize_text,
    apply_retention,
    pseudonymize,
    purge_expired,
)


class TestAnonymizeText:
    def test_redacts_sa_phone_number(self):
        result = anonymize_text("Bel my asseblief by 082 123 4567 môre")
        assert "082 123 4567" not in result
        assert "[REDACTED:sa_phone]" in result

    def test_redacts_email_and_id_number(self):
        text = "Stuur dit na jan@example.co.za met ID 8001015009087"
        result = anonymize_text(text)
        assert "jan@example.co.za" not in result
        assert "8001015009087" not in result

    def test_keeps_ordinary_afrikaans_text(self):
        text = "Hy het gesê ek lieg, maar ek het die waarheid gepraat."
        assert anonymize_text(text) == text

    def test_non_string_input_is_returned_unchanged(self):
        assert anonymize_text(None) is None
        assert anonymize_text(42) == 42


class TestPseudonymize:
    def test_is_deterministic(self):
        assert pseudonymize("Alice", salt="s") == pseudonymize("Alice", salt="s")

    def test_differs_for_different_values(self):
        assert pseudonymize("Alice", salt="s") != pseudonymize("Bob", salt="s")

    def test_differs_for_different_salts(self):
        assert pseudonymize("Alice", salt="s1") != pseudonymize("Alice", salt="s2")


class TestRetentionPolicy:
    def test_defaults_are_positive(self):
        policy = RetentionPolicy()
        assert policy.temp_hours > 0
        assert policy.uploads_days > 0

    def test_rejects_negative_values(self):
        with pytest.raises(ValueError):
            RetentionPolicy(temp_hours=-1)

    def test_from_env(self, monkeypatch):
        monkeypatch.setenv("RETENTION_TEMP_HOURS", "6")
        monkeypatch.setenv("RETENTION_UPLOADS_DAYS", "7")
        policy = RetentionPolicy.from_env()
        assert policy.temp_hours == 6
        assert policy.uploads_days == 7

    def test_as_dict_round_trips_fields(self):
        data = RetentionPolicy().as_dict()
        assert set(data) == {"temp_hours", "uploads_days", "reports_days", "logs_days", "audit_days"}


class TestPurgeExpired:
    def _make_file(self, path: Path, age_hours: int) -> Path:
        path.write_text("evidence", encoding="utf-8")
        old = path.stat().st_mtime - age_hours * 3600
        import os

        os.utime(path, (old, old))
        return path

    def test_removes_only_expired_files(self, tmp_path):
        old_file = self._make_file(tmp_path / "old.txt", age_hours=48)
        fresh_file = self._make_file(tmp_path / "fresh.txt", age_hours=1)

        removed = purge_expired(tmp_path, timedelta(hours=24))

        assert removed == 1
        assert not old_file.exists()
        assert fresh_file.exists()

    def test_dry_run_keeps_files(self, tmp_path):
        old_file = self._make_file(tmp_path / "old.txt", age_hours=48)
        removed = purge_expired(tmp_path, timedelta(hours=24), dry_run=True)
        assert removed == 1
        assert old_file.exists()

    def test_missing_directory_is_a_noop(self, tmp_path):
        assert purge_expired(tmp_path / "missing", timedelta(days=1)) == 0

    def test_apply_retention_targets_named_directories(self, tmp_path):
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir()
        self._make_file(temp_dir / "old.txt", age_hours=48)

        results = apply_retention(
            RetentionPolicy(temp_hours=24, uploads_days=30),
            {"temp": temp_dir, "uploads": tmp_path / "missing"},
        )

        assert results["temp"] == 1
        assert results["uploads"] == 0


class TestAuditLog:
    def test_records_and_verifies(self, tmp_path):
        log = AuditLog(tmp_path / "audit.jsonl")
        log.record("case_opened", {"case_id": "CASE_001"})
        log.record("evidence_hashed", {"case_id": "CASE_001", "sha256": "abc"})
        assert log.verify() is True

    def test_tampering_breaks_verification(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        log = AuditLog(path)
        log.record("case_opened", {"case_id": "CASE_001"})
        log.record("evidence_hashed", {"case_id": "CASE_001"})

        lines = path.read_text(encoding="utf-8").splitlines()
        first = json.loads(lines[0])
        first["details"]["case_id"] = "CASE_TAMPERED"
        lines[0] = json.dumps(first)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        assert log.verify() is False

    def test_empty_or_missing_log_verifies(self, tmp_path):
        assert AuditLog(tmp_path / "missing.jsonl").verify() is True

    def test_entries_are_chained(self, tmp_path):
        path = tmp_path / "audit.jsonl"
        log = AuditLog(path)
        first = log.record("a")
        second = log.record("b")
        assert second["prev_hash"] == first["hash"]


class TestDataClassification:
    def test_levels_are_ordered_by_sensitivity(self):
        levels = [level.value for level in DataClassification]
        assert levels == ["public", "internal", "confidential", "special_personal"]
