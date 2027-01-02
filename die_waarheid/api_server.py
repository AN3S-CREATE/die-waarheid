"""
FastAPI backend for the Die Waarheid React frontend.

Provides REST endpoints for transcription, forensic audio analysis and
speaker training. Uploads are streamed to disk with a hard size limit, every
long-running operation is bounded by a timeout, and errors are logged with a
request ID instead of leaking internals to clients.
"""

import asyncio
import logging
import os
import secrets
import sys
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Security, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional observability (build item 12): initialised only when configured.
_sentry_dsn = os.getenv("SENTRY_DSN", "").strip()
if _sentry_dsn:
    try:
        import sentry_sdk

        sentry_sdk.init(dsn=_sentry_dsn, traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.1")))
        logger.info("Sentry initialised")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Sentry initialisation failed: %s", exc)

if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": "die-waarheid"}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        trace.set_tracer_provider(provider)
        logger.info("OpenTelemetry initialised")
    except Exception as exc:  # noqa: BLE001
        logger.warning("OpenTelemetry initialisation failed: %s", exc)

# Ensure legacy absolute imports (config/src.*) resolve reliably.
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# Import advanced security features (optional).
try:
    from .src.security import (
        add_security_headers,
        sanitize_user_input,
        security_validator,
        validate_file_security,
        validate_request_security,
    )

    ADVANCED_SECURITY_AVAILABLE = True
except ImportError:
    try:
        from src.security import (
            add_security_headers,
            sanitize_user_input,
            security_validator,
            validate_file_security,
            validate_request_security,
        )

        ADVANCED_SECURITY_AVAILABLE = True
    except ImportError:
        logger.warning("Advanced security module not available, using basic security")
        ADVANCED_SECURITY_AVAILABLE = False

try:
    from .config import AUDIO_DIR, DATA_DIR
    from .src.metrics import metrics
    from .src.privacy import AuditLog
    from .src.speaker_identification import SpeakerIdentificationSystem
except ImportError:
    from config import AUDIO_DIR, DATA_DIR
    from src.metrics import metrics
    from src.privacy import AuditLog
    from src.speaker_identification import SpeakerIdentificationSystem

if TYPE_CHECKING:  # Heavy audio dependencies are imported lazily at runtime.
    from .src.forensics import ForensicsEngine
    from .src.whisper_transcriber import WhisperTranscriber


def _import_forensics_engine():
    """Import ForensicsEngine in both package and flat execution modes."""
    try:
        from .src.forensics import ForensicsEngine
    except ImportError:
        from src.forensics import ForensicsEngine
    return ForensicsEngine


def _import_whisper_transcriber():
    """Import WhisperTranscriber in both package and flat execution modes."""
    try:
        from .src.whisper_transcriber import WhisperTranscriber
    except ImportError:
        from src.whisper_transcriber import WhisperTranscriber
    return WhisperTranscriber


def _import_chat_parser():
    """Import WhatsAppParser in both package and flat execution modes."""
    try:
        from .src.chat_parser import WhatsAppParser
    except ImportError:
        from src.chat_parser import WhatsAppParser
    return WhatsAppParser


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ENVIRONMENT = os.getenv("ENVIRONMENT", "development").lower()
IS_PRODUCTION = ENVIRONMENT in {"production", "prod", "staging"}

API_KEY = os.getenv("API_KEY")
if not API_KEY:
    if IS_PRODUCTION:
        raise RuntimeError("API_KEY environment variable is required in non-development environments")
    API_KEY = secrets.token_urlsafe(32)
    logger.warning(
        "No API_KEY configured. Generated an ephemeral development key for this process; "
        "set API_KEY in .env so the frontend and API agree."
    )

MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 500 * 1024 * 1024))  # 500 MB default
TRANSCRIPTION_TIMEOUT = int(os.getenv("TRANSCRIPTION_TIMEOUT", 300))
ANALYSIS_TIMEOUT = int(os.getenv("ANALYSIS_TIMEOUT", 180))
UPLOAD_CHUNK_SIZE = 1024 * 1024
SECURITY_HEADER_SAMPLE = 64 * 1024
ALLOWED_AUDIO_EXTENSIONS = ['.wav', '.mp3', '.mp4', '.m4a', '.flac', '.ogg', '.opus', '.aac']
ALLOWED_CHAT_EXTENSIONS = ['.txt']
CHAT_PREVIEW_LIMIT = 200

# ---------------------------------------------------------------------------
# Application and rate limiter
# ---------------------------------------------------------------------------

limiter = Limiter(key_func=get_remote_address)

# Global service instances
transcriber: Optional["WhisperTranscriber"] = None
forensics_engine: Optional["ForensicsEngine"] = None
speaker_system: Optional[SpeakerIdentificationSystem] = None

# Tamper-evident record of operational events (no personal content).
audit_log = AuditLog(Path(DATA_DIR) / "audit" / "api_audit.jsonl")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize services on startup and release them on shutdown."""
    global forensics_engine, speaker_system

    logger.info("Initializing services...")
    audit_log.record("service_started", {"environment": ENVIRONMENT})

    try:
        speaker_system = SpeakerIdentificationSystem("MAIN_CASE")
        logger.info("Speaker identification system initialized")
    except Exception as exc:  # noqa: BLE001 - startup must not crash the API
        logger.exception("Failed to initialize speaker system: %s", exc)

    try:
        ForensicsEngine = _import_forensics_engine()

        forensics_engine = ForensicsEngine(use_cache=True)
        logger.info("Forensics engine initialized")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to initialize forensics engine: %s", exc)

    stop_health_monitoring = None
    try:
        try:
            from .src.health_monitor import start_health_monitoring, stop_health_monitoring
        except ImportError:
            from src.health_monitor import start_health_monitoring, stop_health_monitoring

        start_health_monitoring()
        logger.info("Health monitoring started")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to start health monitoring: %s", exc)

    try:
        from src.jobs import get_job_manager

        get_job_manager().start()
        logger.info("Background job queue started")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Background job queue unavailable: %s", exc)

    yield

    try:
        from src.jobs import get_job_manager

        get_job_manager().shutdown(wait=False)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Background job queue shutdown failed: %s", exc)
    if stop_health_monitoring is not None:
        try:
            stop_health_monitoring()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to stop health monitoring: %s", exc)
    if speaker_system is not None:
        try:
            speaker_system.close()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to close speaker system: %s", exc)
    audit_log.record("service_stopped", {})
    logger.info("Services stopped")


app = FastAPI(
    title="Die Waarheid API",
    description="Forensic Analysis API for WhatsApp Communications",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Bearer auth. auto_error=False lets us return a 401 with WWW-Authenticate
# instead of FastAPI's default 403 for a missing header.
security = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# Request/response models
# ---------------------------------------------------------------------------


class TranscriptionRequest(BaseModel):
    """Validated transcription options."""

    language: str = Field(default="af", pattern="^(af|en|nl)$")
    model_size: str = Field(default="small", pattern="^(tiny|base|small|medium|large)$")

    @field_validator('language')
    @classmethod
    def validate_language(cls, value: str) -> str:
        if value not in {'af', 'en', 'nl'}:
            raise ValueError('Language must be af, en, or nl')
        return value


class SpeakerInitRequest(BaseModel):
    """Two participants for an investigation."""

    participant_a: str = Field(..., min_length=1, max_length=100)
    participant_b: str = Field(..., min_length=1, max_length=100)

    @field_validator('participant_a', 'participant_b')
    @classmethod
    def validate_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError('Participant name cannot be empty')
        return cleaned


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


async def verify_api_key(credentials: Optional[HTTPAuthorizationCredentials] = Security(security)) -> str:
    """Verify the bearer API key using a constant-time comparison."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=401,
            detail="Missing API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not secrets.compare_digest(credentials.credentials, API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


# ---------------------------------------------------------------------------
# Upload handling
# ---------------------------------------------------------------------------


async def save_upload_to_temp(file: UploadFile, allowed_extensions: Optional[list] = None) -> Path:
    """
    Stream an upload to a temporary file while enforcing the size limit.

    Only the first 64 KiB are retained for magic-number and content checks, so
    a 500 MB upload never has to fit in memory twice. ``allowed_extensions``
    defaults to the audio formats; text exports pass their own list.

    Args:
        file: Uploaded file.
        allowed_extensions: Permitted lowercase suffixes.

    Returns:
        Path to the temporary file; the caller must delete it.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename")

    allowed_extensions = allowed_extensions or ALLOWED_AUDIO_EXTENSIONS
    suffix = Path(file.filename).suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix or 'unknown'}'. Allowed: {', '.join(allowed_extensions)}",
        )

    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp_path = Path(tmp_file.name)
    size = 0
    header = b""

    try:
        while True:
            chunk = await file.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=f"File too large. Maximum size: {MAX_FILE_SIZE / (1024 * 1024):.0f}MB",
                )
            if len(header) < SECURITY_HEADER_SAMPLE:
                header += chunk[: SECURITY_HEADER_SAMPLE - len(header)]
            tmp_file.write(chunk)
        tmp_file.close()

        if size == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        if ADVANCED_SECURITY_AVAILABLE:
            validate_file_security(header, file.filename, allowed_extensions)

        return tmp_path

    except BaseException:
        tmp_file.close()
        tmp_path.unlink(missing_ok=True)
        raise


async def validate_file_security_and_size(file: UploadFile) -> None:
    """Backward-compatible validation helper that streams and discards."""
    tmp_path = await save_upload_to_temp(file)
    tmp_path.unlink(missing_ok=True)


async def validate_file_size(file: UploadFile) -> None:
    """Legacy alias kept for backward compatibility."""
    await validate_file_security_and_size(file)


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://localhost:5173,http://localhost:8501,"
        "http://127.0.0.1:3000,http://127.0.0.1:5173,http://127.0.0.1:8501",
    ).split(",")
    if origin.strip()
]

if IS_PRODUCTION and "*" in ALLOWED_ORIGINS:
    raise RuntimeError("Wildcard CORS origin is not allowed in production; set ALLOWED_ORIGINS explicitly")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "Accept", "Origin", "X-Requested-With", "X-Request-ID"],
    expose_headers=["X-Request-ID"],
    max_age=3600,
)


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request ID, record metrics and expose the ID in the response."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    request.state.request_id = request_id
    started = time.perf_counter()
    metrics.inc_inflight(1)

    try:
        response = await call_next(request)
    except Exception:
        route = request.scope.get("route")
        path = getattr(route, "path", None) or "unmatched"
        metrics.observe_request(request.method, path, 500, time.perf_counter() - started)
        raise
    finally:
        metrics.inc_inflight(-1)

    route = request.scope.get("route")
    path = getattr(route, "path", None) or "unmatched"
    metrics.observe_request(request.method, path, response.status_code, time.perf_counter() - started)
    response.headers["X-Request-ID"] = request_id
    return response


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    """Validate incoming requests and add security headers to responses."""
    if ADVANCED_SECURITY_AVAILABLE:
        try:
            validate_request_security(request)
        except HTTPException:
            raise
        except Exception:
            logger.exception("Security validation failed; continuing with default policy")

    response = await call_next(request)

    if ADVANCED_SECURITY_AVAILABLE:
        response = add_security_headers(response)
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log unexpected errors and return a generic response with the request ID."""
    request_id = getattr(request.state, "request_id", None)
    logger.exception("Unhandled error request_id=%s path=%s", request_id, request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/")
async def root():
    """Root endpoint with basic service information."""
    return {
        "name": "Die Waarheid API",
        "version": "1.0.0",
        "status": "running",
        "security": "enhanced" if ADVANCED_SECURITY_AVAILABLE else "basic",
    }


@app.get("/api/health")
@limiter.limit("30/minute")
async def health_check(request: Request):
    """Health check endpoint. Returns 503 when a core service failed to start."""
    components = {
        "transcriber_loaded": transcriber is not None,
        "forensics_engine": forensics_engine is not None,
        "speaker_system": speaker_system is not None,
        "advanced_security": ADVANCED_SECURITY_AVAILABLE,
    }
    healthy = components["forensics_engine"] and components["speaker_system"]
    health_info = {
        "status": "healthy" if healthy else "degraded",
        "components": components,
        "security": "enhanced" if ADVANCED_SECURITY_AVAILABLE else "basic",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": getattr(request.state, "request_id", None),
    }

    try:
        try:
            from .src.gpu_manager import gpu_manager, is_gpu_available
        except ImportError:
            from src.gpu_manager import gpu_manager, is_gpu_available

        health_info["gpu"] = {
            "available": is_gpu_available(),
            "optimization_enabled": True,
        }
        if is_gpu_available():
            gpu_stats = gpu_manager.get_performance_stats()
            health_info["gpu"]["device_count"] = gpu_stats.get("device_count", 0)
            memory_info = gpu_manager.get_memory_info()
            if memory_info.get("available", False):
                health_info["gpu"]["memory"] = {
                    "total_mb": memory_info.get("total_mb", 0),
                    "free_mb": memory_info.get("free_mb", 0),
                    "utilization_percent": memory_info.get("utilization_percent", 0),
                }
    except ImportError:
        health_info["gpu"] = {"available": False, "optimization_enabled": False}
    except Exception as exc:  # noqa: BLE001 - health must never fail on optional data
        logger.warning("Error getting GPU information for health check: %s", exc)
        health_info["gpu"] = {"available": False, "optimization_enabled": False, "error": str(exc)}

    return JSONResponse(status_code=200 if healthy else 503, content=health_info)


@app.get("/api/metrics")
@limiter.limit("30/minute")
async def get_metrics(request: Request, api_key: str = Depends(verify_api_key)):
    """Prometheus-compatible process metrics (authenticated)."""
    return PlainTextResponse(metrics.render_prometheus(), media_type="text/plain; version=0.0.4")


@app.get("/api/metrics/summary")
@limiter.limit("30/minute")
async def get_metrics_summary(request: Request, api_key: str = Depends(verify_api_key)):
    """Compact JSON summary of process metrics (authenticated)."""
    return metrics.snapshot()


@app.get("/api/security/status")
@limiter.limit("10/minute")
async def security_status(request: Request, api_key: str = Depends(verify_api_key)):
    """Get security system status and statistics (authenticated)."""
    if not ADVANCED_SECURITY_AVAILABLE:
        return {"security_enabled": False, "message": "Advanced security module not available"}

    try:
        security_report = security_validator.get_security_report()
        return {"security_enabled": True, "timestamp": datetime.now(timezone.utc).isoformat(), **security_report}
    except Exception:
        logger.exception("Error getting security status")
        raise HTTPException(status_code=500, detail="Error retrieving security status")


@app.get("/api/gpu/status")
@limiter.limit("10/minute")
async def gpu_status(request: Request, api_key: str = Depends(verify_api_key)):
    """Get GPU status and performance information (authenticated)."""
    try:
        try:
            from .src.gpu_manager import gpu_manager, is_gpu_available
        except ImportError:
            from src.gpu_manager import gpu_manager, is_gpu_available

        if not is_gpu_available():
            return {
                "gpu_available": False,
                "message": "GPU not available or optimization disabled",
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }

        gpu_stats = gpu_manager.get_performance_stats()
        memory_info = gpu_manager.get_memory_info()
        optimization_settings = {
            model_size: gpu_manager.optimize_model_loading(model_size) for model_size in ["tiny", "small", "medium", "large"]
        }

        gpu_status_info = {
            "gpu_available": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "performance_stats": gpu_stats,
            "memory_info": memory_info,
            "optimization_settings": optimization_settings,
            "environment_config": {
                "ENABLE_GPU": os.getenv("ENABLE_GPU", "true"),
                "FORCE_CPU": os.getenv("FORCE_CPU", "false"),
                "GPU_MEMORY_FRACTION": os.getenv("GPU_MEMORY_FRACTION", "0.8"),
                "GPU_MEMORY_GROWTH": os.getenv("GPU_MEMORY_GROWTH", "true"),
            },
        }

        if transcriber is not None:
            try:
                gpu_status_info["transcriber_gpu_info"] = transcriber.get_gpu_performance_info()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Error getting transcriber GPU info: %s", exc)
                gpu_status_info["transcriber_gpu_info"] = {"error": "unavailable"}

        return gpu_status_info

    except ImportError:
        return {
            "gpu_available": False,
            "message": "GPU optimization module not available",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception:
        logger.exception("Error getting GPU status")
        raise HTTPException(status_code=500, detail="Error retrieving GPU status")


@app.post("/api/transcribe")
@limiter.limit("10/minute")
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    language: str = Form("af"),
    model_size: str = Form("small"),
    api_key: str = Depends(verify_api_key),
):
    """Transcribe an audio file to text (authenticated)."""
    global transcriber

    tmp_path = None
    try:
        tmp_path = await save_upload_to_temp(file)

        if ADVANCED_SECURITY_AVAILABLE:
            language = sanitize_user_input(language, max_length=10)
            model_size = sanitize_user_input(model_size, max_length=20)

        if language not in {'af', 'en', 'nl'}:
            raise HTTPException(status_code=400, detail="Invalid language. Must be af, en, or nl")
        if model_size not in {'tiny', 'base', 'small', 'medium', 'large'}:
            raise HTTPException(status_code=400, detail="Invalid model size")

        if transcriber is None or transcriber.model_size != model_size:
            logger.info("Loading Whisper %s model...", model_size)
            WhisperTranscriber = _import_whisper_transcriber()

            transcriber = WhisperTranscriber(model_size)

        logger.info("Transcribing %s with language=%s", file.filename, language)
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(transcriber.transcribe, tmp_path, language),
                timeout=TRANSCRIPTION_TIMEOUT,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=f"Transcription timed out after {TRANSCRIPTION_TIMEOUT} seconds",
            )

        audit_log.record(
            "transcription_completed",
            {
                "request_id": getattr(request.state, "request_id", None),
                "suffix": tmp_path.suffix,
                "size_bytes": tmp_path.stat().st_size,
            },
        )
        return result

    except HTTPException:
        raise
    except Exception:
        logger.exception("Transcription error for %s", file.filename)
        raise HTTPException(status_code=500, detail="Transcription failed")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.post("/api/analyze")
@limiter.limit("10/minute")
async def analyze_audio(request: Request, file: UploadFile = File(...), api_key: str = Depends(verify_api_key)):
    """Perform forensic audio analysis (authenticated)."""
    global forensics_engine

    if forensics_engine is None:
        ForensicsEngine = _import_forensics_engine()

        forensics_engine = ForensicsEngine(use_cache=True)

    tmp_path = None
    try:
        tmp_path = await save_upload_to_temp(file)
        logger.info("Analyzing %s", file.filename)
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(forensics_engine.analyze, tmp_path),
                timeout=ANALYSIS_TIMEOUT,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=f"Analysis timed out after {ANALYSIS_TIMEOUT} seconds",
            )
        audit_log.record(
            "audio_analysis_completed",
            {
                "request_id": getattr(request.state, "request_id", None),
                "suffix": tmp_path.suffix,
                "size_bytes": tmp_path.stat().st_size,
            },
        )
        return result

    except HTTPException:
        raise
    except Exception:
        logger.exception("Analysis error for %s", file.filename)
        raise HTTPException(status_code=500, detail="Audio analysis failed")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.get("/api/speakers")
@limiter.limit("30/minute")
async def get_speakers(request: Request, api_key: str = Depends(verify_api_key)):
    """Get all speaker profiles (authenticated)."""
    global speaker_system

    if speaker_system is None:
        speaker_system = SpeakerIdentificationSystem("MAIN_CASE")

    try:
        participants = speaker_system.get_all_participants()
        return [
            {
                "participant_id": p.participant_id,
                "primary_username": p.primary_username,
                "assigned_role": p.assigned_role.value,
                "voice_note_count": p.voice_note_count,
                "message_count": p.message_count,
                "confidence_score": p.confidence_score,
                "voice_fingerprints": len(p.voice_fingerprints),
            }
            for p in participants
        ]
    except Exception:
        logger.exception("Get speakers error")
        raise HTTPException(status_code=500, detail="Could not retrieve speaker profiles")


@app.post("/api/speakers/initialize")
@limiter.limit("10/minute")
async def initialize_speakers(request: Request, data: SpeakerInitRequest, api_key: str = Depends(verify_api_key)):
    """Initialize an investigation with two participants (authenticated)."""
    global speaker_system

    if speaker_system is None:
        speaker_system = SpeakerIdentificationSystem("MAIN_CASE")

    try:
        logger.info("Initializing investigation for two participants")
        participant_a_id, participant_b_id = speaker_system.initialize_investigation(data.participant_a, data.participant_b)
        audit_log.record("speaker_investigation_initialized", {"request_id": getattr(request.state, "request_id", None)})
        return {
            "success": True,
            "message": "Investigation initialized",
            "participant_a_id": participant_a_id,
            "participant_b_id": participant_b_id,
        }
    except Exception:
        logger.exception("Initialize speakers error")
        raise HTTPException(status_code=500, detail="Could not initialize investigation")


@app.post("/api/speakers/train")
@limiter.limit("10/minute")
async def train_speaker(
    request: Request,
    file: UploadFile = File(...),
    participant_id: str = Form(...),
    api_key: str = Depends(verify_api_key),
):
    """Train a speaker with a voice sample (authenticated)."""
    global speaker_system

    if speaker_system is None:
        speaker_system = SpeakerIdentificationSystem("MAIN_CASE")

    participant_id = participant_id.strip()
    if not participant_id or len(participant_id) > 100:
        raise HTTPException(status_code=400, detail="Invalid participant ID")

    tmp_path = None
    try:
        tmp_path = await save_upload_to_temp(file)

        participants = speaker_system.get_all_participants()
        participant = next((p for p in participants if p.participant_id == participant_id), None)
        if not participant:
            raise HTTPException(status_code=404, detail="Participant not found")

        logger.info("Training %s with %s", participant_id, file.filename)
        result_id = await asyncio.to_thread(
            speaker_system.register_voice_note, participant.primary_username, tmp_path, datetime.now()
        )
        audit_log.record("speaker_voice_sample_trained", {"request_id": getattr(request.state, "request_id", None)})
        return {"success": True, "message": "Voice sample trained successfully", "participant_id": result_id}

    except HTTPException:
        raise
    except Exception:
        logger.exception("Train speaker error")
        raise HTTPException(status_code=500, detail="Speaker training failed")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.get("/api/files/count")
@limiter.limit("30/minute")
async def get_file_count(request: Request, api_key: str = Depends(verify_api_key)):
    """Count stored audio files (authenticated)."""
    try:
        count = sum(len(list(AUDIO_DIR.rglob(f"*.{ext}"))) for ext in ['mp3', 'wav', 'opus', 'ogg', 'm4a', 'aac'])
        return {"count": count}
    except Exception:
        logger.exception("File count error")
        return {"count": 0}


@app.post("/api/chat/analyze")
@limiter.limit("10/minute")
async def analyze_chat(request: Request, file: UploadFile = File(...), api_key: str = Depends(verify_api_key)):
    """
    Parse a WhatsApp chat export (.txt) and return metadata, statistics and a
    bounded message preview (authenticated).

    Only aggregate data and the first CHAT_PREVIEW_LIMIT messages are returned;
    the audit log records the file size and message count, never chat content.
    """
    tmp_path = None
    try:
        tmp_path = await save_upload_to_temp(file, allowed_extensions=ALLOWED_CHAT_EXTENSIONS)

        WhatsAppParser = _import_chat_parser()
        parser = WhatsAppParser()

        try:
            success, parse_message = await asyncio.wait_for(
                asyncio.to_thread(parser.parse_file, tmp_path),
                timeout=ANALYSIS_TIMEOUT,
            )
        except asyncio.TimeoutError:
            raise HTTPException(
                status_code=504,
                detail=f"Chat parsing timed out after {ANALYSIS_TIMEOUT} seconds",
            )

        if not success:
            logger.warning("Chat parse failed for %s: %s", file.filename, parse_message)
            raise HTTPException(status_code=400, detail="Could not parse chat export")

        metadata = parser.get_metadata()
        statistics = parser.get_statistics()
        messages = parser.get_messages()

        start = metadata.get('start_date')
        end = metadata.get('end_date')

        audit_log.record(
            "chat_analysis_completed",
            {
                "request_id": getattr(request.state, "request_id", None),
                "size_bytes": tmp_path.stat().st_size,
                "message_count": len(messages),
            },
        )

        return {
            "success": True,
            "metadata": {
                "total_messages": int(metadata.get('total_messages', 0)),
                "unique_senders": int(metadata.get('unique_senders', 0)),
                "participants": list(metadata.get('participants', [])),
                "start_date": start.isoformat() if start else None,
                "end_date": end.isoformat() if end else None,
                "duration_days": int(metadata.get('duration_days', 0)),
                "system_messages": int(metadata.get('system_messages', 0)),
                "user_messages": int(metadata.get('user_messages', 0)),
            },
            "statistics": {
                "messages_per_participant": {
                    str(k): int(v) for k, v in statistics.get('messages_per_participant', {}).items()
                },
                "messages_per_day": {str(k): int(v) for k, v in statistics.get('messages_per_day', {}).items()},
                "messages_per_hour": {str(k): int(v) for k, v in statistics.get('messages_per_hour', {}).items()},
                "message_types": {str(k): int(v) for k, v in statistics.get('message_types', {}).items()},
                "average_message_length": round(float(statistics.get('average_message_length') or 0), 2),
                "longest_message": int(statistics.get('longest_message') or 0),
                "shortest_message": int(statistics.get('shortest_message') or 0),
            },
            "messages": [
                {
                    "timestamp": message.get('timestamp').isoformat() if message.get('timestamp') else None,
                    "sender": message.get('sender', 'Unknown'),
                    "text": (message.get('text') or '')[:500],
                    "message_type": message.get('message_type', 'text'),
                    "is_system": bool(message.get('is_system')),
                }
                for message in messages[:CHAT_PREVIEW_LIMIT]
            ],
            "preview_count": min(len(messages), CHAT_PREVIEW_LIMIT),
            "total_messages": len(messages),
        }

    except HTTPException:
        raise
    except Exception:
        logger.exception("Chat analysis error for %s", file.filename)
        raise HTTPException(status_code=500, detail="Chat analysis failed")
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Build items 1-9: jobs, cases/wizard, triage, reviewer, watch, export, intake
# ---------------------------------------------------------------------------


def _case_manager():
    try:
        from .src.cases import CaseManager
    except ImportError:
        from src.cases import CaseManager
    return CaseManager()


def _review_store():
    try:
        from .src.reviewer import ReviewStore
    except ImportError:
        from src.reviewer import ReviewStore
    return ReviewStore(audit=audit_log)


def _job_manager():
    try:
        from .src.jobs import get_job_manager
    except ImportError:
        from src.jobs import get_job_manager
    return get_job_manager()


def _handle_transcribe_job(payload, job):
    global transcriber
    path = Path(payload["path"])
    job.set_progress(10)
    job.raise_if_cancelled()
    if transcriber is None or transcriber.model_size != payload.get("model_size", "small"):
        WhisperTranscriber = _import_whisper_transcriber()
        transcriber = WhisperTranscriber(payload.get("model_size", "small"))
    job.set_progress(40)
    result = transcriber.transcribe(path, payload.get("language", "af"))
    job.set_progress(100)
    return {"path": str(path), "result": result}


def _handle_analyse_job(payload, job):
    global forensics_engine
    path = Path(payload["path"])
    job.set_progress(15)
    job.raise_if_cancelled()
    if forensics_engine is None:
        ForensicsEngine = _import_forensics_engine()
        forensics_engine = ForensicsEngine(use_cache=True)
    job.set_progress(50)
    result = forensics_engine.analyze(path)
    job.set_progress(100)
    return {"path": str(path), "result": result}


def _handle_chat_job(payload, job):
    path = Path(payload["path"])
    job.set_progress(20)
    job.raise_if_cancelled()
    WhatsAppParser = _import_chat_parser()
    parser = WhatsAppParser()
    success, message = parser.parse_file(path)
    if not success:
        raise ValueError(message or "Chat parse failed")
    job.set_progress(100)
    return {"path": str(path), "metadata": parser.get_metadata(), "statistics": parser.get_statistics()}


def _handle_report_job(payload, job):
    job.set_progress(30)
    job.raise_if_cancelled()
    try:
        from .src.report_export import build_redacted_bundle
    except ImportError:
        from src.report_export import build_redacted_bundle
    case = _case_manager().get_case(payload.get("case_id", ""))
    data = build_redacted_bundle(case, payload.get("sections") or {}, template=payload.get("template", "detailed"))
    job.set_progress(100)
    return {"size_bytes": len(data)}


def _register_job_handlers(manager):
    manager.register("transcribe", _handle_transcribe_job)
    manager.register("analyse", _handle_analyse_job)
    manager.register("chat_analyse", _handle_chat_job)
    manager.register("report", _handle_report_job)
    return manager


class JobCreateRequest(BaseModel):
    kind: str = Field(pattern="^(transcribe|analyse|chat_analyse|report)$")
    payload: dict = Field(default_factory=dict)
    case_id: Optional[str] = None
    max_attempts: int = Field(default=3, ge=1, le=10)


class CaseCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    lawful_basis: Optional[str] = None
    participants: list = Field(default_factory=list)
    retention_days: Optional[int] = Field(default=None, ge=1, le=3650)


class CaseStageRequest(BaseModel):
    stage: str = Field(pattern="^(import|transcribe|analyse|review|report)$")
    status: str = Field(default="running", pattern="^(pending|running|succeeded|failed)$")
    detail: dict = Field(default_factory=dict)


class ReviewDecisionRequest(BaseModel):
    finding_id: str = Field(min_length=1, max_length=300)
    decision: str = Field(pattern="^(accepted|rejected|needs_review)$")
    note: str = Field(default="", max_length=2000)
    reviewer: str = Field(default="", max_length=100)


class TriageRequest(BaseModel):
    paths: list = Field(default_factory=list)
    sample_text: str = ""
    participants: list = Field(default_factory=list)


class WatchStartRequest(BaseModel):
    directory: str = Field(min_length=1)
    recursive: bool = True


class IntakeEmailRequest(BaseModel):
    output_dir: str = Field(min_length=1)


@app.post("/api/jobs")
@limiter.limit("30/minute")
async def create_job(request: Request, data: JobCreateRequest, api_key: str = Depends(verify_api_key)):
    """Enqueue a background job (item 2)."""
    manager = _register_job_handlers(_job_manager())
    job = manager.submit(data.kind, data.payload, case_id=data.case_id, max_attempts=data.max_attempts)
    audit_log.record("job_submitted", {"kind": data.kind, "case_id": data.case_id, "job_id": job.id})
    return job.to_dict()


@app.get("/api/jobs")
@limiter.limit("60/minute")
async def list_jobs(
    request: Request, kind: Optional[str] = None, case_id: Optional[str] = None, api_key: str = Depends(verify_api_key)
):
    manager = _job_manager()
    return [job.to_dict() for job in manager.list_jobs(kind=kind, case_id=case_id)]


@app.get("/api/jobs/stats")
@limiter.limit("30/minute")
async def job_stats(request: Request, api_key: str = Depends(verify_api_key)):
    return _job_manager().stats()


@app.get("/api/jobs/{job_id}")
@limiter.limit("60/minute")
async def get_job(request: Request, job_id: str, api_key: str = Depends(verify_api_key)):
    job = _job_manager().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
@limiter.limit("30/minute")
async def cancel_job(request: Request, job_id: str, api_key: str = Depends(verify_api_key)):
    if not _job_manager().cancel(job_id):
        raise HTTPException(status_code=404, detail="Job not found or already finished")
    audit_log.record("job_cancelled", {"job_id": job_id})
    return {"success": True, "job_id": job_id}


@app.post("/api/jobs/{job_id}/retry")
@limiter.limit("30/minute")
async def retry_job(request: Request, job_id: str, api_key: str = Depends(verify_api_key)):
    manager = _register_job_handlers(_job_manager())
    job = manager.retry(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    audit_log.record("job_retried", {"job_id": job_id})
    return job.to_dict()


@app.post("/api/cases")
@limiter.limit("30/minute")
async def create_case(request: Request, data: CaseCreateRequest, api_key: str = Depends(verify_api_key)):
    """Create a case and its resumable wizard steps (items 1, 6)."""
    case = _case_manager().create_case(data.name, data.lawful_basis, data.participants, data.retention_days)
    audit_log.record("case_created", {"case_id": case["case_id"]})
    return case


@app.get("/api/cases")
@limiter.limit("60/minute")
async def list_cases(request: Request, status: Optional[str] = None, api_key: str = Depends(verify_api_key)):
    return _case_manager().list_cases(status=status)


@app.get("/api/cases/{case_id}")
@limiter.limit("60/minute")
async def get_case(request: Request, case_id: str, api_key: str = Depends(verify_api_key)):
    try:
        return _case_manager().get_case(case_id)
    except Exception:
        raise HTTPException(status_code=404, detail="Case not found")


@app.post("/api/cases/{case_id}/stages/{stage}")
@limiter.limit("60/minute")
async def set_case_stage(
    request: Request, case_id: str, stage: str, data: CaseStageRequest, api_key: str = Depends(verify_api_key)
):
    """Advance/resume a wizard step (item 1)."""
    try:
        case = _case_manager().set_stage(case_id, stage, data.status, data.detail)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    audit_log.record("case_stage_updated", {"case_id": case_id, "stage": stage, "status": data.status})
    return case


@app.post("/api/cases/{case_id}/archive")
@limiter.limit("30/minute")
async def archive_case(request: Request, case_id: str, api_key: str = Depends(verify_api_key)):
    try:
        case = _case_manager().archive_case(case_id)
    except Exception:
        raise HTTPException(status_code=404, detail="Case not found")
    audit_log.record("case_archived", {"case_id": case_id})
    return case


@app.delete("/api/cases/{case_id}")
@limiter.limit("10/minute")
async def erase_case(request: Request, case_id: str, api_key: str = Depends(verify_api_key)):
    """One-click erasure tombstone (item 6)."""
    try:
        case = _case_manager().erase_case(case_id)
    except Exception:
        raise HTTPException(status_code=404, detail="Case not found")
    audit_log.record("case_erased", {"case_id": case_id})
    return case


@app.post("/api/triage")
@limiter.limit("30/minute")
async def triage_import(request: Request, data: TriageRequest, api_key: str = Depends(verify_api_key)):
    """Auto-triage an import batch (item 3)."""
    try:
        from .src.triage import ImportTriager
    except ImportError:
        from src.triage import ImportTriager
    triager = ImportTriager()
    plan = triager.triage_files(
        [Path(p) for p in data.paths],
        sample_text=data.sample_text,
        participants=data.participants,
    )
    audit_log.record("import_triaged", {"new": len(plan.new_files), "duplicates": len(plan.duplicates)})
    return plan.to_dict()


@app.get("/api/reviewer/findings/{case_id}")
@limiter.limit("60/minute")
async def reviewer_findings(request: Request, case_id: str, api_key: str = Depends(verify_api_key)):
    """Ranked review queue. Reads the same analysis tables the UI pages use (item 5)."""
    try:
        from .src.database import DatabaseManager
        from .src.reviewer import ReviewStore, collect_findings, rank_findings
    except ImportError:
        from src.database import DatabaseManager
        from src.reviewer import ReviewStore, collect_findings, rank_findings
    db = DatabaseManager()
    findings = collect_findings(
        analysis_results=db.get_analysis_results(case_id),
        evidence_scores=db.get_high_stress_results(case_id),
    )
    ranked = rank_findings(findings)
    decisions = ReviewStore(audit=audit_log).latest_decisions(case_id)
    for finding in ranked:
        finding["decision"] = decisions.get(str(finding.get("id", "")))
    return ranked


@app.post("/api/reviewer/decisions/{case_id}")
@limiter.limit("60/minute")
async def reviewer_decision(
    request: Request, case_id: str, data: ReviewDecisionRequest, api_key: str = Depends(verify_api_key)
):
    try:
        return _review_store().decide(case_id, data.finding_id, data.decision, data.note, data.reviewer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/reviewer/decisions/{case_id}")
@limiter.limit("60/minute")
async def reviewer_decisions(request: Request, case_id: str, api_key: str = Depends(verify_api_key)):
    return _review_store().list_decisions(case_id)


@app.post("/api/cases/{case_id}/watch/start")
@limiter.limit("10/minute")
async def start_watch(request: Request, case_id: str, data: WatchStartRequest, api_key: str = Depends(verify_api_key)):
    """Start watch-folder ingestion for a case (item 4)."""
    try:
        from .src.watcher import WatchFolderService, register_watch_service
    except ImportError:
        from src.watcher import WatchFolderService, register_watch_service

    def _on_file(event):
        audit_log.record("watch_file_ingested", {"case_id": case_id, "kind": event.kind, "sha256": event.sha256})

    service = WatchFolderService(Path(data.directory), _on_file, recursive=data.recursive)
    service.start()
    register_watch_service(case_id, service)
    audit_log.record("watch_started", {"case_id": case_id})
    return service.status()


@app.get("/api/cases/{case_id}/watch")
@limiter.limit("30/minute")
async def watch_status(request: Request, case_id: str, api_key: str = Depends(verify_api_key)):
    try:
        from .src.watcher import get_watch_service
    except ImportError:
        from src.watcher import get_watch_service
    service = get_watch_service(case_id)
    if service is None:
        raise HTTPException(status_code=404, detail="No watch folder for this case")
    return service.status()


@app.post("/api/cases/{case_id}/export")
@limiter.limit("10/minute")
async def export_case(request: Request, case_id: str, template: str = "detailed", api_key: str = Depends(verify_api_key)):
    """One-click redacted export bundle with manifest (item 7)."""
    from fastapi.responses import Response as StarletteResponse

    try:
        from .src.report_export import build_redacted_bundle
    except ImportError:
        from src.report_export import build_redacted_bundle
    case = _case_manager().get_case(case_id)
    data = build_redacted_bundle(case, {}, template=template)
    audit_log.record("case_exported", {"case_id": case_id, "template": template})
    return StarletteResponse(
        content=data,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{case_id}_export.zip"'},
    )


@app.post("/api/intake/email")
@limiter.limit("10/minute")
async def intake_email(
    request: Request, file: UploadFile = File(...), output_dir: str = Form(...), api_key: str = Depends(verify_api_key)
):
    """Extract attachments from an uploaded .eml file (item 9)."""
    try:
        from .src.intake import extract_email_attachments
    except ImportError:
        from src.intake import extract_email_attachments
    raw = await file.read()
    saved = await asyncio.to_thread(extract_email_attachments, raw, Path(output_dir))
    audit_log.record("email_intake", {"count": len(saved)})
    return {"success": True, "attachments": saved}


@app.post("/api/notify/test")
@limiter.limit("10/minute")
async def notify_test(request: Request, api_key: str = Depends(verify_api_key)):
    """Send a test notification to every configured channel (item 8)."""
    try:
        from .src.notifications import notify_job_finished
    except ImportError:
        from src.notifications import notify_job_finished
    results = notify_job_finished({"id": "test", "kind": "test", "status": "succeeded"})
    return {"success": any(results.values()), "channels": results}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "8000")))
