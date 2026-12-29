"""Configuration loading and validation for ClipSense."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path

from dotenv import load_dotenv


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
EMBEDDING_MODEL = "gemini-embedding-001"
RETRIEVER_SEARCH_TYPE = "similarity"
RETRIEVER_K = 4
LLM_MODEL = "gemini-3.5-flash-lite"
LLM_TEMPERATURE = 0.2
TRANSCRIPT_LANGUAGES = ("en",)
REQUEST_TIMEOUT = 60.0
MAX_RETRIES = 3
SUMMARY_MAX_CHARS = 160_000
SUMMARY_SAMPLE_WINDOW_CHARS = 4_000

MAX_VIDEO_DURATION_SECONDS = 3_600
MAX_TRANSCRIPT_CHARS = 100_000
MAX_TRANSCRIPT_SEGMENTS = 3_000
MAX_TRANSCRIPT_CHUNKS = 160

MAX_VIDEO_DURATION_ENV = "CLIPSENSE_MAX_VIDEO_DURATION_SECONDS"
MAX_TRANSCRIPT_CHARS_ENV = "CLIPSENSE_MAX_TRANSCRIPT_CHARS"
MAX_TRANSCRIPT_SEGMENTS_ENV = "CLIPSENSE_MAX_TRANSCRIPT_SEGMENTS"
MAX_TRANSCRIPT_CHUNKS_ENV = "CLIPSENSE_MAX_TRANSCRIPT_CHUNKS"
SUPADATA_API_KEY_ENV = "SUPADATA_API_KEY"

_PLACEHOLDER_API_KEY = "your_gemini_api_key_here"
_PLACEHOLDER_SUPADATA_KEY = "your_supadata_api_key"


def _resolve_bounded_env_int(
    name: str,
    default: int,
    *,
    min_value: int,
    max_value: int,
) -> int:
    """Resolve optional integer cap from env with safe fallback and bounds clamping."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    if parsed < min_value:
        return min_value
    if parsed > max_value:
        return max_value
    return parsed


class ConfigurationError(ValueError):
    """Raised when required application configuration is missing or invalid."""


def _validate_runtime_parameters(
    *,
    request_timeout: float,
    max_retries: int,
    summary_max_chars: int,
    summary_sample_window_chars: int,
    max_video_duration_seconds: int,
    max_transcript_chars: int,
    max_transcript_segments: int,
    max_transcript_chunks: int,
) -> None:
    if not math.isfinite(request_timeout) or request_timeout <= 0:
        raise ConfigurationError(
            "request_timeout must be a finite number greater than 0."
        )
    if isinstance(max_retries, bool) or max_retries < 1:
        raise ConfigurationError("max_retries must be at least 1.")
    if (
        isinstance(summary_max_chars, bool)
        or not isinstance(summary_max_chars, int)
        or summary_max_chars < 500
    ):
        raise ConfigurationError("summary_max_chars must be an integer of at least 500.")
    if (
        isinstance(summary_sample_window_chars, bool)
        or not isinstance(summary_sample_window_chars, int)
        or summary_sample_window_chars < 100
    ):
        raise ConfigurationError(
            "summary_sample_window_chars must be an integer of at least 100."
        )
    if (
        isinstance(max_video_duration_seconds, bool)
        or not isinstance(max_video_duration_seconds, int)
        or max_video_duration_seconds < 1
    ):
        raise ConfigurationError(
            "max_video_duration_seconds must be a positive integer."
        )
    if (
        isinstance(max_transcript_chars, bool)
        or not isinstance(max_transcript_chars, int)
        or max_transcript_chars < 1
    ):
        raise ConfigurationError("max_transcript_chars must be a positive integer.")
    if (
        isinstance(max_transcript_segments, bool)
        or not isinstance(max_transcript_segments, int)
        or max_transcript_segments < 1
    ):
        raise ConfigurationError("max_transcript_segments must be a positive integer.")
    if (
        isinstance(max_transcript_chunks, bool)
        or not isinstance(max_transcript_chunks, int)
        or max_transcript_chunks < 1
    ):
        raise ConfigurationError("max_transcript_chunks must be a positive integer.")


@dataclass(frozen=True)
class RuntimeSettings:
    """Non-Gemini runtime configuration plus independent server-managed Supadata key."""

    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    embedding_model: str = EMBEDDING_MODEL
    retriever_search_type: str = RETRIEVER_SEARCH_TYPE
    retriever_k: int = RETRIEVER_K
    llm_model: str = LLM_MODEL
    llm_temperature: float = LLM_TEMPERATURE
    transcript_languages: tuple[str, ...] = TRANSCRIPT_LANGUAGES
    request_timeout: float = REQUEST_TIMEOUT
    max_retries: int = MAX_RETRIES
    summary_max_chars: int = SUMMARY_MAX_CHARS
    summary_sample_window_chars: int = SUMMARY_SAMPLE_WINDOW_CHARS
    supadata_api_key: str | None = field(default=None, repr=False)
    max_video_duration_seconds: int = field(
        default_factory=lambda: _resolve_bounded_env_int(
            MAX_VIDEO_DURATION_ENV,
            MAX_VIDEO_DURATION_SECONDS,
            min_value=60,
            max_value=43_200,
        )
    )
    max_transcript_chars: int = field(
        default_factory=lambda: _resolve_bounded_env_int(
            MAX_TRANSCRIPT_CHARS_ENV,
            MAX_TRANSCRIPT_CHARS,
            min_value=1_000,
            max_value=2_000_000,
        )
    )
    max_transcript_segments: int = field(
        default_factory=lambda: _resolve_bounded_env_int(
            MAX_TRANSCRIPT_SEGMENTS_ENV,
            MAX_TRANSCRIPT_SEGMENTS,
            min_value=10,
            max_value=100_000,
        )
    )
    max_transcript_chunks: int = field(
        default_factory=lambda: _resolve_bounded_env_int(
            MAX_TRANSCRIPT_CHUNKS_ENV,
            MAX_TRANSCRIPT_CHUNKS,
            min_value=5,
            max_value=5_000,
        )
    )

    def __post_init__(self) -> None:
        _validate_runtime_parameters(
            request_timeout=self.request_timeout,
            max_retries=self.max_retries,
            summary_max_chars=self.summary_max_chars,
            summary_sample_window_chars=self.summary_sample_window_chars,
            max_video_duration_seconds=self.max_video_duration_seconds,
            max_transcript_chars=self.max_transcript_chars,
            max_transcript_segments=self.max_transcript_segments,
            max_transcript_chunks=self.max_transcript_chunks,
        )


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for ClipSense."""

    gemini_api_key: str = field(repr=False)
    chunk_size: int = CHUNK_SIZE
    chunk_overlap: int = CHUNK_OVERLAP
    embedding_model: str = EMBEDDING_MODEL
    retriever_search_type: str = RETRIEVER_SEARCH_TYPE
    retriever_k: int = RETRIEVER_K
    llm_model: str = LLM_MODEL
    llm_temperature: float = LLM_TEMPERATURE
    transcript_languages: tuple[str, ...] = TRANSCRIPT_LANGUAGES
    request_timeout: float = REQUEST_TIMEOUT
    max_retries: int = MAX_RETRIES
    summary_max_chars: int = SUMMARY_MAX_CHARS
    summary_sample_window_chars: int = SUMMARY_SAMPLE_WINDOW_CHARS
    supadata_api_key: str | None = field(default=None, repr=False)
    max_video_duration_seconds: int = field(
        default_factory=lambda: _resolve_bounded_env_int(
            MAX_VIDEO_DURATION_ENV,
            MAX_VIDEO_DURATION_SECONDS,
            min_value=60,
            max_value=43_200,
        )
    )
    max_transcript_chars: int = field(
        default_factory=lambda: _resolve_bounded_env_int(
            MAX_TRANSCRIPT_CHARS_ENV,
            MAX_TRANSCRIPT_CHARS,
            min_value=1_000,
            max_value=2_000_000,
        )
    )
    max_transcript_segments: int = field(
        default_factory=lambda: _resolve_bounded_env_int(
            MAX_TRANSCRIPT_SEGMENTS_ENV,
            MAX_TRANSCRIPT_SEGMENTS,
            min_value=10,
            max_value=100_000,
        )
    )
    max_transcript_chunks: int = field(
        default_factory=lambda: _resolve_bounded_env_int(
            MAX_TRANSCRIPT_CHUNKS_ENV,
            MAX_TRANSCRIPT_CHUNKS,
            min_value=5,
            max_value=5_000,
        )
    )

    def __post_init__(self) -> None:
        _validate_runtime_parameters(
            request_timeout=self.request_timeout,
            max_retries=self.max_retries,
            summary_max_chars=self.summary_max_chars,
            summary_sample_window_chars=self.summary_sample_window_chars,
            max_video_duration_seconds=self.max_video_duration_seconds,
            max_transcript_chars=self.max_transcript_chars,
            max_transcript_segments=self.max_transcript_segments,
            max_transcript_chunks=self.max_transcript_chunks,
        )


def _parse_float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a valid positive number.") from exc


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a valid positive integer.") from exc


def load_runtime_config(dotenv_path: str | Path | None = None) -> RuntimeSettings:
    """Load non-Gemini runtime settings and independent Supadata key without requiring GEMINI_API_KEY."""
    load_dotenv(dotenv_path=dotenv_path)
    request_timeout = _parse_float_env("GEMINI_REQUEST_TIMEOUT", REQUEST_TIMEOUT)
    max_retries = _parse_int_env("GEMINI_MAX_RETRIES", MAX_RETRIES)
    raw_supadata = os.getenv(SUPADATA_API_KEY_ENV, "").strip()
    supadata_api_key = (
        raw_supadata
        if raw_supadata and raw_supadata != _PLACEHOLDER_SUPADATA_KEY
        else None
    )
    return RuntimeSettings(
        request_timeout=request_timeout,
        max_retries=max_retries,
        supadata_api_key=supadata_api_key,
    )


def load_config(dotenv_path: str | Path | None = None) -> Settings:
    """Load environment variables via python-dotenv and validate Gemini settings."""
    runtime = load_runtime_config(dotenv_path=dotenv_path)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == _PLACEHOLDER_API_KEY:
        raise ConfigurationError(
            "GEMINI_API_KEY is missing or unset. "
            "Set a valid GEMINI_API_KEY in your environment or .env file."
        )
    return Settings(
        gemini_api_key=api_key,
        request_timeout=runtime.request_timeout,
        max_retries=runtime.max_retries,
        supadata_api_key=runtime.supadata_api_key,
        max_video_duration_seconds=runtime.max_video_duration_seconds,
        max_transcript_chars=runtime.max_transcript_chars,
        max_transcript_segments=runtime.max_transcript_segments,
        max_transcript_chunks=runtime.max_transcript_chunks,
    )
