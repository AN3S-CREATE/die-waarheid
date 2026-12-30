"""Unit tests for the security validation and sanitisation layer."""

import uuid

import pytest
from fastapi import HTTPException
from src.security import SecurityValidator, sanitize_user_input


@pytest.fixture()
def validator():
    return SecurityValidator()


class TestSanitizeTextInput:
    def test_ordinary_afrikaans_text_is_not_flagged(self, validator):
        # A single '&' is normal prose and used to be treated as command injection.
        result = validator.sanitize_text_input("Jy & ek het gister gesels", max_length=100)
        assert "Jy" in result and "gesels" in result

    def test_script_tag_is_rejected(self, validator):
        with pytest.raises(HTTPException) as exc:
            validator.sanitize_text_input("<script>alert(1)</script>")
        assert exc.value.status_code == 400

    def test_command_substitution_is_rejected(self, validator):
        with pytest.raises(HTTPException):
            sanitize_user_input("$(rm -rf /)")

    def test_template_injection_is_rejected(self, validator):
        with pytest.raises(HTTPException):
            sanitize_user_input("{{ 7 * 7 }}")

    def test_overlong_input_is_rejected(self, validator):
        with pytest.raises(HTTPException) as exc:
            validator.sanitize_text_input("a" * 20, max_length=10)
        assert exc.value.status_code == 413

    def test_non_string_returns_empty(self, validator):
        assert validator.sanitize_text_input(None) == ""

    def test_control_characters_are_removed(self, validator):
        result = validator.sanitize_text_input("hello\x00world\x07", max_length=100)
        assert "\x00" not in result and "\x07" not in result

    def test_injection_event_does_not_store_raw_input(self, validator):
        with pytest.raises(HTTPException):
            validator.sanitize_text_input("<script>secret</script>")
        event = validator.security_events[-1]
        assert "input" not in event["details"]
        assert "input_sha256_16" in event["details"]


class TestSanitizeFilename:
    def test_strips_path_traversal(self, validator):
        assert validator.sanitize_filename("../../etc/passwd") == "passwd"

    def test_replaces_windows_reserved_characters(self, validator):
        result = validator.sanitize_filename('a<b>c:d"e|f?.wav')
        assert not any(char in result for char in '<>:"|?')

    def test_empty_name_gets_a_generated_fallback(self, validator):
        assert validator.sanitize_filename("   ").startswith("file_")

    def test_long_name_is_truncated_preserving_extension(self, validator):
        result = validator.sanitize_filename("x" * 300 + ".wav")
        assert len(result) <= 255
        assert result.endswith(".wav")


class TestFileUploadValidation:
    def _wav(self, payload=b""):
        return b"RIFF" + (36 + len(payload)).to_bytes(4, "little") + b"WAVE" + payload

    def test_valid_wav_is_accepted(self, validator):
        ok, message = validator.validate_file_upload(self._wav(b"\x00" * 64), "note.wav", [".wav"])
        assert ok, message

    def test_disallowed_extension_is_rejected(self, validator):
        ok, message = validator.validate_file_upload(b"MZ...", "malware.exe", [".wav"])
        assert not ok
        assert "not allowed" in message

    def test_wrong_magic_is_rejected(self, validator):
        ok, message = validator.validate_file_upload(b"not a wav at all", "note.wav", [".wav"])
        assert not ok
        assert "doesn't match" in message

    def test_mp4_signature_at_offset_four_is_accepted(self, validator):
        content = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
        ok, message = validator.validate_file_upload(content, "clip.mp4", [".mp4"])
        assert ok, message

    def test_audio_with_script_like_bytes_is_not_a_false_positive(self, validator):
        # '<%' occurs naturally in compressed audio and must not block a valid WAV.
        content = self._wav(b"\x00<%<script\x00" + b"\x01" * 64)
        ok, message = validator.validate_file_upload(content, "note.wav", [".wav"])
        assert ok, message

    def test_text_file_with_script_content_is_rejected(self, validator):
        ok, message = validator.validate_file_upload(b"<script>alert(1)</script>", "payload.txt", [".txt"])
        assert not ok
        assert "malicious" in message

    def test_oversized_file_is_rejected(self, validator):
        ok, message = validator.validate_file_upload(b"RIFF....WAVE" + b"x" * 100, "note.wav", [".wav"], max_size=10)
        assert not ok
        assert "too large" in message


class TestRateLimiting:
    def test_limit_blocks_after_threshold(self, validator):
        endpoint = f"/api/test-{uuid.uuid4().hex}"
        results = [validator.check_rate_limit("127.0.0.1", endpoint, requests_limit=2, window_seconds=60)[0] for _ in range(3)]
        assert results == [True, True, False]

    def test_different_clients_have_separate_buckets(self, validator):
        endpoint = f"/api/test-{uuid.uuid4().hex}"
        assert validator.check_rate_limit("10.0.0.1", endpoint, requests_limit=1, window_seconds=60)[0]
        assert validator.check_rate_limit("10.0.0.2", endpoint, requests_limit=1, window_seconds=60)[0]

    def test_blocked_response_includes_retry_after(self, validator):
        endpoint = f"/api/test-{uuid.uuid4().hex}"
        validator.check_rate_limit("127.0.0.1", endpoint, requests_limit=1, window_seconds=30)
        allowed, info = validator.check_rate_limit("127.0.0.1", endpoint, requests_limit=1, window_seconds=30)
        assert not allowed
        assert info["retry_after"] == 30


class TestSecurityHeaders:
    def test_expected_headers_are_present(self, validator):
        headers = validator.generate_security_headers()
        for name in ("X-Content-Type-Options", "X-Frame-Options", "Content-Security-Policy", "Referrer-Policy"):
            assert name in headers

    def test_security_report_shape(self, validator):
        report = validator.get_security_report()
        assert "security_events_count" in report
        assert "configuration" in report
