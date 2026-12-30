"""API contract tests for the FastAPI server."""

import pytest
from api_server import API_KEY, app
from fastapi.testclient import TestClient

AUTH = {"Authorization": f"Bearer {API_KEY}"}


@pytest.fixture(scope="module")
def client():
    # No context manager: these tests exercise routing/auth without starting
    # the heavy audio services in the lifespan.
    return TestClient(app)


class TestPublicEndpoints:
    def test_root(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert response.json()["name"] == "Die Waarheid API"

    def test_health_returns_component_status(self, client):
        response = client.get("/api/health")
        assert response.status_code in (200, 503)
        body = response.json()
        assert body["status"] in ("healthy", "degraded")
        assert "components" in body
        assert "timestamp" in body

    def test_request_id_header_is_echoed(self, client):
        response = client.get("/", headers={"X-Request-ID": "test-request-id"})
        assert response.headers["X-Request-ID"] == "test-request-id"

    def test_request_id_is_generated_when_absent(self, client):
        response = client.get("/")
        assert response.headers.get("X-Request-ID")

    def test_security_headers_are_added(self, client):
        response = client.get("/")
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
        assert response.headers.get("X-Frame-Options") == "DENY"

    def test_unknown_route_is_404(self, client):
        assert client.get("/api/does-not-exist").status_code == 404


class TestAuthentication:
    @pytest.mark.parametrize(
        "method,path",
        [
            ("get", "/api/speakers"),
            ("get", "/api/files/count"),
            ("get", "/api/metrics"),
            ("get", "/api/security/status"),
            ("get", "/api/gpu/status"),
        ],
    )
    def test_protected_endpoints_require_auth(self, client, method, path):
        response = getattr(client, method)(path)
        assert response.status_code == 401
        assert response.headers.get("WWW-Authenticate") == "Bearer"

    def test_wrong_key_is_rejected(self, client):
        response = client.get("/api/speakers", headers={"Authorization": "Bearer wrong-key"})
        assert response.status_code == 401

    def test_malformed_header_is_rejected(self, client):
        assert client.get("/api/speakers", headers={"Authorization": API_KEY}).status_code == 401

    def test_valid_key_is_accepted(self, client):
        assert client.get("/api/files/count", headers=AUTH).status_code == 200


class TestMetrics:
    def test_prometheus_output_shape(self, client):
        client.get("/")
        response = client.get("/api/metrics", headers=AUTH)
        assert response.status_code == 200
        text = response.text
        assert "die_waarheid_http_requests_total" in text
        assert "die_waarheid_uptime_seconds" in text
        assert "die_waarheid_http_request_duration_seconds_count" in text

    def test_summary_shape(self, client):
        response = client.get("/api/metrics/summary", headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        assert {"uptime_seconds", "requests_total", "errors_total", "inflight_requests"} <= set(body)


class TestUploadValidation:
    def test_missing_file_is_422(self, client):
        assert client.post("/api/transcribe", headers=AUTH).status_code == 422

    def test_unsupported_extension_is_rejected(self, client):
        response = client.post(
            "/api/transcribe",
            headers=AUTH,
            files={"file": ("malware.exe", b"MZ not audio", "application/octet-stream")},
        )
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    def test_empty_audio_upload_is_rejected(self, client):
        response = client.post(
            "/api/transcribe",
            headers=AUTH,
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert response.status_code == 400
        assert "empty" in response.json()["detail"]

    def test_wrong_magic_is_rejected(self, client):
        response = client.post(
            "/api/transcribe",
            headers=AUTH,
            files={"file": ("fake.wav", b"not a wave file", "audio/wav")},
        )
        assert response.status_code == 400

    def test_oversized_upload_is_rejected(self, client, monkeypatch):
        import api_server

        monkeypatch.setattr(api_server, "MAX_FILE_SIZE", 10)
        response = client.post(
            "/api/transcribe",
            headers=AUTH,
            files={"file": ("big.wav", b"RIFF" + b"x" * 100, "audio/wav")},
        )
        assert response.status_code == 413


class TestCors:
    def test_allowed_origin_is_echoed(self, client):
        response = client.options(
            "/api/speakers",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"

    def test_disallowed_origin_is_not_echoed(self, client):
        response = client.options(
            "/api/speakers",
            headers={
                "Origin": "http://evil.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.headers.get("access-control-allow-origin") is None


class TestChatAnalysis:
    EXPORT = (
        "[22/12/2026, 09:15:01] Alice: Hello there\n"
        "[22/12/2026, 09:16:10] Bob: Hi Alice, how are you?\n"
        "[22/12/2026, 09:17:00] Alice: I am fine thanks\n"
    )

    def _upload(self, client, content: bytes, filename: str = "chat.txt"):
        return client.post(
            "/api/chat/analyze",
            headers=AUTH,
            files={"file": (filename, content, "text/plain")},
        )

    def test_requires_auth(self, client):
        response = client.post(
            "/api/chat/analyze",
            files={"file": ("chat.txt", b"hello", "text/plain")},
        )
        assert response.status_code == 401

    def test_rejects_unsupported_extension(self, client):
        response = self._upload(client, b"%PDF", filename="chat.pdf")
        assert response.status_code == 400
        assert "Unsupported file type" in response.json()["detail"]

    def test_rejects_empty_file(self, client):
        response = self._upload(client, b"")
        assert response.status_code == 400
        assert "empty" in response.json()["detail"]

    def test_rejects_script_content(self, client):
        response = self._upload(client, b"<script>alert(1)</script>")
        assert response.status_code == 400
        assert "malicious" in response.json()["detail"].lower()

    def test_analyzes_valid_export(self, client):
        response = self._upload(client, self.EXPORT.encode("utf-8"))
        assert response.status_code == 200

        body = response.json()
        assert body["success"] is True
        assert body["metadata"]["total_messages"] == 3
        assert set(body["metadata"]["participants"]) == {"Alice", "Bob"}
        assert body["metadata"]["duration_days"] == 0
        assert body["statistics"]["messages_per_participant"] == {"Alice": 2, "Bob": 1}
        assert body["statistics"]["message_types"] == {"text": 3}
        assert body["total_messages"] == 3
        assert body["preview_count"] == 3
        assert body["messages"][0]["sender"] == "Alice"
        assert body["messages"][0]["timestamp"].startswith("2026-12-22T09:15:01")

    def test_rejects_audio_extension(self, client):
        response = self._upload(client, b"RIFF....WAVE", filename="voice.wav")
        assert response.status_code == 400
