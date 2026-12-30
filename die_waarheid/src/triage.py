"""
Import triage (build item 3).

Given freshly imported files, decide — before any expensive work:

- the likely language (Afrikaans/English heuristics so Whisper is not wasted),
- the Whisper model size from audio duration,
- which files are duplicates by SHA-256,
- which participants can be auto-enrolled from the first messages,
- which new voice notes actually need a transcription job.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

AFRIKAANS_MARKERS = {
    "die",
    "ek",
    "jy",
    "hy",
    "sy",
    "ons",
    "hulle",
    "het",
    "nie",
    "om",
    "van",
    "met",
    "vir",
    "aan",
    "by",
    "te",
    "in",
    "op",
    "uit",
    "waarom",
    "hoekom",
    "asseblief",
    "dankie",
    "more",
    "goed",
    "wat",
    "wie",
    "wanneer",
    "hoeveel",
    "jou",
    "my",
    "ons",
    "julle",
    "hulle",
    "dit",
    "dit",
    "weet",
    "kan",
    "wil",
}
ENGLISH_MARKERS = {
    "the",
    "you",
    "are",
    "have",
    "has",
    "what",
    "when",
    "where",
    "why",
    "who",
    "please",
    "thanks",
    "thank",
    "morning",
    "good",
    "your",
    "yours",
    "with",
    "from",
    "this",
    "that",
    "will",
    "would",
    "can",
    "could",
    "should",
}

AUDIO_SUFFIXES = {".wav", ".mp3", ".opus", ".ogg", ".m4a", ".aac", ".flac"}


def detect_language(text: str) -> str:
    """
    Bucket text into ``af``, ``en`` or ``unknown`` from marker-word density.

    Deliberately conservative: short or mixed text returns ``unknown`` so the
    caller can fall back to Whisper auto-detection instead of guessing wrong.
    """
    if not text or not text.strip():
        return "unknown"
    tokens = re.findall(r"[A-Za-zÀ-ÿ']+", text.lower())
    if len(tokens) < 8:
        sample = " ".join(tokens)
        score_af = sum(1 for token in tokens if token in AFRIKAANS_MARKERS)
        score_en = sum(1 for token in tokens if token in ENGLISH_MARKERS)
        if score_af >= 2 and score_af > score_en:
            return "af"
        if score_en >= 2 and score_en > score_af:
            return "en"
        return "unknown"

    sample = tokens[:2000]
    score_af = sum(1 for token in sample if token in AFRIKAANS_MARKERS)
    score_en = sum(1 for token in sample if token in ENGLISH_MARKERS)
    if score_af == 0 and score_en == 0:
        return "unknown"
    ratio = score_af / max(1, score_af + score_en)
    if ratio >= 0.6:
        return "af"
    if ratio <= 0.4:
        return "en"
    return "unknown"


def pick_whisper_model(duration_seconds: float) -> str:
    """Choose a model from duration: short notes stay fast, long ones get accuracy."""
    if duration_seconds <= 0:
        return "tiny"
    if duration_seconds < 60:
        return "small"
    if duration_seconds < 600:
        return "small"
    if duration_seconds < 1800:
        return "medium"
    return "large"


def hash_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class TriagePlan:
    language: str
    whisper_model: str
    new_files: List[Dict[str, Any]] = field(default_factory=list)
    duplicates: List[Dict[str, Any]] = field(default_factory=list)
    participants: List[str] = field(default_factory=list)
    queue_transcription: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "language": self.language,
            "whisper_model": self.whisper_model,
            "new_files": self.new_files,
            "duplicates": self.duplicates,
            "participants": self.participants,
            "queue_transcription": self.queue_transcription,
        }


def _duration_seconds(path: Path) -> float:
    try:
        import soundfile as sf

        info = sf.info(str(path))
        if info.frames and info.samplerate:
            return info.frames / float(info.samplerate)
    except Exception:
        pass
    try:
        from mutagen import File as MutagenFile

        media = MutagenFile(str(path))
        if media is not None and media.info is not None and getattr(media.info, "length", None):
            return float(media.info.length)
    except Exception:
        pass
    return 0.0


class ImportTriager:
    """Applies dedupe + language + model selection to an import batch."""

    def __init__(self, known_hashes: Optional[set] = None):
        self.known_hashes = set(known_hashes or set())

    def register_hash(self, digest: str) -> None:
        self.known_hashes.add(digest)

    def triage_files(
        self,
        files: Sequence[Path],
        *,
        sample_text: str = "",
        participants: Optional[Sequence[str]] = None,
        durations: Optional[Dict[str, float]] = None,
    ) -> TriagePlan:
        paths = [Path(f) for f in files]
        language = detect_language(sample_text) if sample_text else "unknown"
        if language == "unknown" and participants:
            language = detect_language(" ".join(participants))

        seen: Dict[str, str] = {digest: digest for digest in self.known_hashes}
        plan = TriagePlan(language=language, whisper_model="small", participants=list(participants or []))
        total_duration = 0.0

        for path in paths:
            if not path.is_file():
                plan.duplicates.append({"path": str(path), "reason": "missing"})
                continue
            digest = hash_file(path)
            entry = {
                "path": str(path),
                "name": path.name,
                "sha256": digest,
                "suffix": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
            }
            if digest in seen:
                plan.duplicates.append({**entry, "reason": "duplicate_content"})
                continue
            seen[digest] = digest
            self.register_hash(digest)
            plan.new_files.append(entry)

            if path.suffix.lower() in AUDIO_SUFFIXES:
                duration = (durations or {}).get(str(path))
                if duration is None:
                    duration = _duration_seconds(path)
                total_duration += float(duration or 0.0)
                plan.queue_transcription.append(
                    {
                        **entry,
                        "duration_seconds": float(duration or 0.0),
                        "language": language if language != "unknown" else "af",
                        "model_size": pick_whisper_model(float(duration or 0.0)),
                    }
                )

        longest = max((entry["duration_seconds"] for entry in plan.queue_transcription), default=total_duration)
        plan.whisper_model = pick_whisper_model(longest if longest else total_duration)
        return plan

    @staticmethod
    def enrol_participants_from_messages(messages: Sequence[Dict[str, Any]], limit: int = 2) -> List[str]:
        """First distinct senders in a chat export become the enrolled pair."""
        participants: List[str] = []
        for message in messages:
            sender = str(message.get("sender", "")).strip()
            if sender and sender not in participants:
                participants.append(sender)
            if len(participants) >= limit:
                break
        return participants
