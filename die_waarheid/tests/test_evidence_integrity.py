"""Unit tests for the evidence integrity manifest."""

import json
from pathlib import Path

import pytest
from src.evidence_integrity import build_manifest, hash_file, load_manifest, verify_manifest, write_manifest


class TestHashFile:
    def test_known_digest(self, tmp_path):
        path = tmp_path / "evidence.bin"
        path.write_bytes(b"die waarheid")
        assert hash_file(path) == "e86064117382b84c58c387f65668da04488de1fdec2dd15e0528885b133ffa83"

    def test_same_content_same_digest(self, tmp_path):
        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"same")
        b.write_bytes(b"same")
        assert hash_file(a) == hash_file(b)

    def test_different_content_different_digest(self, tmp_path):
        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"one")
        b.write_bytes(b"two")
        assert hash_file(a) != hash_file(b)


class TestManifest:
    def _evidence(self, root: Path) -> list:
        (root / "audio").mkdir()
        first = root / "audio" / "note1.wav"
        second = root / "audio" / "note2.wav"
        first.write_bytes(b"first")
        second.write_bytes(b"second")
        return [first, second]

    def test_build_and_verify_round_trip(self, tmp_path):
        evidence_dir = tmp_path / "evidence"
        evidence_dir.mkdir()
        files = self._evidence(evidence_dir)

        manifest = build_manifest(files, case_id="CASE_001", base_dir=evidence_dir)
        manifest_path = write_manifest(manifest, tmp_path / "manifest.json")

        assert manifest["case_id"] == "CASE_001"
        assert {entry["path"] for entry in manifest["files"]} == {"audio/note1.wav", "audio/note2.wav"}

        report = verify_manifest(manifest_path, evidence_dir)
        assert report["ok"] is True
        assert len(report["verified"]) == 2

    def test_tampered_file_is_reported(self, tmp_path):
        evidence_dir = tmp_path / "evidence"
        evidence_dir.mkdir()
        files = self._evidence(evidence_dir)
        manifest_path = write_manifest(
            build_manifest(files, case_id="CASE", base_dir=evidence_dir), tmp_path / "manifest.json"
        )

        files[0].write_bytes(b"tampered")

        report = verify_manifest(manifest_path, evidence_dir)
        assert report["ok"] is False
        assert report["mismatched"][0]["path"] == "audio/note1.wav"

    def test_missing_file_is_reported(self, tmp_path):
        evidence_dir = tmp_path / "evidence"
        evidence_dir.mkdir()
        files = self._evidence(evidence_dir)
        manifest_path = write_manifest(
            build_manifest(files, case_id="CASE", base_dir=evidence_dir), tmp_path / "manifest.json"
        )

        files[1].unlink()

        report = verify_manifest(manifest_path, evidence_dir)
        assert report["ok"] is False
        assert report["missing"] == ["audio/note2.wav"]

    def test_missing_evidence_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            build_manifest([tmp_path / "nope.wav"], case_id="CASE")

    def test_unsupported_manifest_version_raises(self, tmp_path):
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps({"manifest_version": 999, "files": []}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_manifest(path)

    def test_manifest_is_deterministic_json(self, tmp_path):
        files = self._evidence(tmp_path)
        manifest = build_manifest(files, case_id="CASE")
        path = write_manifest(manifest, tmp_path / "manifest.json")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert loaded["manifest_version"] == 1
        assert len(loaded["files"]) == 2
