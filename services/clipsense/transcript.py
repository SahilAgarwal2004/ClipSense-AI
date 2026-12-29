"""YouTube transcript extraction for ClipSense."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import os
import threading
import time
from typing import Any, Callable, Literal

import httpx
import requests
from youtube_transcript_api import (
    AgeRestricted,
    FailedToCreateConsentCookie,
    InvalidVideoId,
    NoTranscriptFound,
    NotTranslatable,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    TranslationLanguageNotAvailable,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeRequestFailed,
    YouTubeTranscriptApi,
    YouTubeTranscriptApiException,
)

from services.clipsense.config import (
    SUPADATA_API_KEY_ENV,
    Settings,
    TRANSCRIPT_LANGUAGES,
    _PLACEHOLDER_SUPADATA_KEY,
)
from services.clipsense.errors import redact_secrets
from services.clipsense.url_utils import extract_video_id

SUPADATA_TRANSCRIPT_ENDPOINT = "https://api.supadata.ai/v1/transcript"
DEFAULT_SUPADATA_CONNECT_TIMEOUT_SECONDS = 5.0
DEFAULT_SUPADATA_READ_TIMEOUT_SECONDS = 15.0
MAX_SUPADATA_RESPONSE_BYTES = 5 * 1024 * 1024
_SUPADATA_MIN_INTERVAL_SECONDS = 1.05
_SUPADATA_REQUEST_LOCK = threading.Lock()
_supadata_last_dispatch_monotonic: float | None = None


class TranscriptUnavailableError(RuntimeError):
    """Raised when a YouTube transcript cannot be retrieved for a video."""


class InvalidVideoIdError(TranscriptUnavailableError):
    """Raised when YouTube reports that the video ID does not exist or is invalid."""


class VideoUnavailableError(TranscriptUnavailableError):
    """Raised when the target YouTube video cannot be played or accessed."""


class TranscriptsDisabledError(TranscriptUnavailableError):
    """Raised when captions/transcripts are disabled on the target video."""


class TranscriptLanguageUnavailableError(TranscriptUnavailableError):
    """Raised when none of the requested transcript languages are available."""


class TranscriptRequestBlockedError(TranscriptUnavailableError):
    """Raised when YouTube blocks or rate-limits transcript requests."""


class TranscriptNetworkError(TranscriptUnavailableError):
    """Raised when transcript retrieval fails due to network or HTTP transport errors."""


class TranscriptLimitExceededError(TranscriptUnavailableError):
    """Raised when a video's duration, transcript size, or chunk count exceeds ingestion limits."""


TranscriptAvailabilityStatus = Literal["timestamped", "text_only", "unavailable"]


@dataclass(frozen=True)
class TranscriptSegment:
    """Single timestamped YouTube transcript snippet."""

    text: str
    start: float
    duration: float
    end: float = field(init=False)

    def __post_init__(self) -> None:
        start_val = float(self.start)
        duration_val = float(self.duration)
        object.__setattr__(self, "start", start_val)
        object.__setattr__(self, "duration", duration_val)
        object.__setattr__(self, "end", start_val + duration_val)


@dataclass(frozen=True)
class FetchedTranscriptData:
    """Immutable fetched caption segments paired with non-sensitive track metadata."""

    segments: tuple[TranscriptSegment, ...] = field(repr=False)
    language: str | None = None
    language_code: str | None = None
    is_generated: bool | None = None


def _clean_optional_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _to_segment(raw_segment: Any) -> TranscriptSegment:
    if isinstance(raw_segment, TranscriptSegment):
        return raw_segment
    if isinstance(raw_segment, Mapping):
        return TranscriptSegment(
            text=str(raw_segment["text"]),
            start=float(raw_segment.get("start", 0.0)),
            duration=float(raw_segment.get("duration", 0.0)),
        )
    return TranscriptSegment(
        text=str(raw_segment.text),
        start=float(raw_segment.start),
        duration=float(raw_segment.duration),
    )


def _resolve_supadata_api_key(
    explicit_key: str | None = None,
    settings: Settings | None = None,
) -> str | None:
    candidate = explicit_key
    if candidate is None and settings is not None:
        candidate = settings.supadata_api_key
    if candidate is None:
        candidate = os.getenv(SUPADATA_API_KEY_ENV)
    if not isinstance(candidate, str):
        return None
    cleaned = candidate.strip()
    if not cleaned or cleaned == _PLACEHOLDER_SUPADATA_KEY:
        return None
    return cleaned


def _reserve_supadata_dispatch_slot(
    *,
    min_interval_seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
) -> None:
    """Serialize Supadata requests in-process to respect the 1 req/s free-tier ceiling."""
    global _supadata_last_dispatch_monotonic
    interval = (
        _SUPADATA_MIN_INTERVAL_SECONDS
        if min_interval_seconds is None
        else min_interval_seconds
    )
    with _SUPADATA_REQUEST_LOCK:
        now = clock()
        if (
            interval > 0.0
            and _supadata_last_dispatch_monotonic is not None
        ):
            elapsed = now - _supadata_last_dispatch_monotonic
            remaining = interval - elapsed
            if remaining > 0.0:
                sleeper(remaining)
                now = clock()
        _supadata_last_dispatch_monotonic = now


def _parse_non_negative_ms_to_seconds(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid '{field_name}' field in Supadata segment.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        raise ValueError(f"Invalid negative or non-finite '{field_name}' value.")
    return numeric / 1000.0


def _parse_supadata_transcript_payload(
    payload: object,
) -> FetchedTranscriptData:
    """Validate and convert Supadata native JSON payload into FetchedTranscriptData."""
    from services.clipsense.timestamp_grounding import is_valid_timestamp_segment

    if not isinstance(payload, Mapping):
        raise ValueError("Supadata response payload must be a JSON object.")
    if "content" not in payload or not isinstance(payload["content"], list):
        raise ValueError("Supadata response payload is missing a valid 'content' list.")

    raw_items = payload["content"]
    if not raw_items:
        raise TranscriptUnavailableError("No captions available for this video.")

    segments: list[TranscriptSegment] = []
    prev_start: float | None = None
    for item in raw_items:
        if not isinstance(item, Mapping):
            raise ValueError("Supadata segment entry must be a JSON object.")
        text = item.get("text")
        if not isinstance(text, str):
            raise ValueError("Supadata segment is missing string 'text'.")
        if "offset" not in item or "duration" not in item:
            raise ValueError("Supadata segment is missing required timing fields.")
        start_seconds = _parse_non_negative_ms_to_seconds(
            item["offset"], field_name="offset"
        )
        duration_seconds = _parse_non_negative_ms_to_seconds(
            item["duration"], field_name="duration"
        )
        segment = TranscriptSegment(
            text=text,
            start=start_seconds,
            duration=duration_seconds,
        )
        if not is_valid_timestamp_segment(segment):
            raise ValueError("Supadata segment failed timestamp validation.")
        if prev_start is not None and segment.start < prev_start:
            raise ValueError("Supadata transcript segments are out of chronological order.")
        prev_start = segment.start
        segments.append(segment)

    if not any(segment.text.strip() for segment in segments):
        raise TranscriptUnavailableError("No captions available for this video.")

    return FetchedTranscriptData(
        segments=tuple(segments),
        language=None,
        language_code=_clean_optional_text(payload.get("lang")),
        is_generated=None,
    )


def _perform_supadata_native_request(
    *,
    video_id: str,
    target_lang: str,
    api_key: str,
    connect_timeout_seconds: float = DEFAULT_SUPADATA_CONNECT_TIMEOUT_SECONDS,
    read_timeout_seconds: float = DEFAULT_SUPADATA_READ_TIMEOUT_SECONDS,
    max_response_bytes: int = MAX_SUPADATA_RESPONSE_BYTES,
    transport: httpx.BaseTransport | None = None,
    supadata_quota_gate: Any = None,
) -> tuple[int | None, bytes | None, str | None]:
    """Execute one bounded, zero-retry native Supadata GET request cleanly."""
    active_transport = (
        transport if transport is not None else httpx.HTTPTransport(retries=0)
    )
    owns_transport = transport is None
    lease: Any = None
    try:
        timeout = httpx.Timeout(
            timeout=read_timeout_seconds,
            connect=connect_timeout_seconds,
            read=read_timeout_seconds,
            write=connect_timeout_seconds,
            pool=connect_timeout_seconds,
        )
        params = {
            "url": f"https://www.youtube.com/watch?v={video_id}",
            "lang": target_lang,
            "text": "false",
            "mode": "native",
        }
        headers = {
            "x-api-key": api_key,
            "Accept": "application/json",
        }

        if supadata_quota_gate is not None:
            lease = supadata_quota_gate.reserve()

        _reserve_supadata_dispatch_slot()
        try:
            with httpx.Client(
                timeout=timeout,
                follow_redirects=False,
                trust_env=False,
                transport=active_transport,
            ) as client:
                # Commit immediately before the actual single HTTP GET dispatch.
                if lease is not None:
                    lease.commit_before_dispatch()
                with client.stream(
                    "GET",
                    SUPADATA_TRANSCRIPT_ENDPOINT,
                    params=params,
                    headers=headers,
                ) as response:
                    status_code = response.status_code
                    if status_code != 200:
                        return status_code, None, None
                    content_length = response.headers.get("content-length")
                    if content_length is not None:
                        try:
                            if int(content_length) > max_response_bytes:
                                return status_code, None, "response size exceeds limit"
                        except ValueError:
                            return status_code, None, "invalid Content-Length header"
                    collected = bytearray()
                    for chunk in response.iter_bytes():
                        collected.extend(chunk)
                        if len(collected) > max_response_bytes:
                            return status_code, None, "response size exceeds limit"
                    return status_code, bytes(collected), None
        except httpx.TimeoutException:
            return None, None, "timeout"
        except (httpx.HTTPError, OSError):
            return None, None, "network"
    finally:
        try:
            if lease is not None:
                lease.release()
        finally:
            if owns_transport:
                active_transport.close()


def _fetch_via_supadata_native_fallback(
    cleaned_video_id: str,
    languages: Sequence[str],
    primary_exc: BaseException,
    *,
    supadata_api_key: str | None = None,
    transport: httpx.BaseTransport | None = None,
    supadata_quota_gate: Any = None,
) -> FetchedTranscriptData:
    """Invoke Supadata native transcript API once as fallback when YouTube blocks retrieval."""
    resolved_key = _resolve_supadata_api_key(explicit_key=supadata_api_key)
    if resolved_key is None:
        raise TranscriptRequestBlockedError(
            f"YouTube blocked transcript retrieval for video '{cleaned_video_id}', and "
            f"the Supadata transcript fallback is not configured ({SUPADATA_API_KEY_ENV} is unset)."
        ) from primary_exc

    target_lang = "en"
    for candidate_lang in languages:
        cleaned_lang = _clean_optional_text(candidate_lang)
        if cleaned_lang is not None:
            target_lang = cleaned_lang
            break

    status_code, body_bytes, transport_failure = _perform_supadata_native_request(
        video_id=cleaned_video_id,
        target_lang=target_lang,
        api_key=resolved_key,
        transport=transport,
        supadata_quota_gate=supadata_quota_gate,
    )

    if transport_failure == "timeout":
        raise TranscriptRequestBlockedError(
            f"YouTube blocked transcript retrieval for video '{cleaned_video_id}', and "
            "Supadata transcript fallback timed out."
        ) from primary_exc
    if transport_failure == "network":
        raise TranscriptRequestBlockedError(
            f"YouTube blocked transcript retrieval for video '{cleaned_video_id}', and "
            "Supadata transcript fallback encountered a network error."
        ) from primary_exc
    if transport_failure is not None:
        safe_reason = redact_secrets(transport_failure, [resolved_key])
        raise TranscriptRequestBlockedError(
            f"YouTube blocked transcript retrieval for video '{cleaned_video_id}', and "
            f"Supadata transcript fallback failed ({safe_reason})."
        ) from primary_exc

    if status_code in (401, 403):
        raise TranscriptRequestBlockedError(
            f"YouTube blocked transcript retrieval for video '{cleaned_video_id}', and "
            f"Supadata transcript fallback authentication failed (HTTP {status_code})."
        ) from primary_exc
    if status_code == 404:
        raise TranscriptUnavailableError(
            f"Supadata transcript fallback could not find native captions for video "
            f"'{cleaned_video_id}' (HTTP 404)."
        ) from primary_exc
    if status_code == 429:
        raise TranscriptRequestBlockedError(
            f"YouTube blocked transcript retrieval for video '{cleaned_video_id}', and "
            "Supadata transcript fallback reached upstream quota or velocity limits (HTTP 429)."
        ) from primary_exc
    if status_code != 200 or body_bytes is None:
        raise TranscriptRequestBlockedError(
            f"YouTube blocked transcript retrieval for video '{cleaned_video_id}', and "
            f"Supadata transcript fallback failed (HTTP {status_code})."
        ) from primary_exc

    try:
        decoded = json.loads(body_bytes.decode("utf-8"))
        return _parse_supadata_transcript_payload(decoded)
    except TranscriptUnavailableError as exc:
        raise TranscriptUnavailableError(str(exc)) from primary_exc
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        safe_reason = redact_secrets(str(exc), [resolved_key])
        raise TranscriptRequestBlockedError(
            f"YouTube blocked transcript retrieval for video '{cleaned_video_id}', and "
            f"Supadata transcript fallback returned malformed payload: {safe_reason}"
        ) from primary_exc


def _fetch_transcript_data_for_video_id(
    cleaned_video_id: str,
    languages: Sequence[str],
    *,
    supadata_api_key: str | None = None,
    supadata_transport: httpx.BaseTransport | None = None,
    supadata_quota_gate: Any = None,
) -> FetchedTranscriptData:
    if not languages:
        raise ValueError("At least one transcript language must be requested.")

    try:
        api = YouTubeTranscriptApi()
        raw_segments = api.fetch(
            cleaned_video_id,
            languages=list(languages),
        )
    except InvalidVideoId as exc:
        raise InvalidVideoIdError(
            f"Invalid YouTube video ID '{cleaned_video_id}'."
        ) from exc
    except TranscriptsDisabled as exc:
        raise TranscriptsDisabledError(
            "No captions available for this video."
        ) from exc
    except (
        NoTranscriptFound,
        TranslationLanguageNotAvailable,
        NotTranslatable,
    ) as exc:
        raise TranscriptLanguageUnavailableError(
            f"Unable to fetch transcript for video '{cleaned_video_id}': "
            f"no transcript available for language(s) {list(languages)}."
        ) from exc
    except (
        VideoUnavailable,
        VideoUnplayable,
        AgeRestricted,
        PoTokenRequired,
    ) as exc:
        raise VideoUnavailableError(
            f"Video '{cleaned_video_id}' is unavailable: {exc}"
        ) from exc
    except (RequestBlocked, FailedToCreateConsentCookie) as primary_exc:
        return _fetch_via_supadata_native_fallback(
            cleaned_video_id,
            languages,
            primary_exc,
            supadata_api_key=supadata_api_key,
            transport=supadata_transport,
            supadata_quota_gate=supadata_quota_gate,
        )
    except (
        YouTubeRequestFailed,
        requests.RequestException,
        TimeoutError,
        ConnectionError,
        OSError,
    ) as exc:
        raise TranscriptNetworkError(
            f"Network error while fetching transcript for video '{cleaned_video_id}': {exc}"
        ) from exc
    except YouTubeTranscriptApiException as exc:
        raise TranscriptUnavailableError(
            f"Unable to fetch transcript for video '{cleaned_video_id}': {exc}"
        ) from exc

    segments = tuple(_to_segment(segment) for segment in raw_segments)
    if not any(segment.text.strip() for segment in segments):
        raise TranscriptUnavailableError("No captions available for this video.")

    raw_generated = getattr(raw_segments, "is_generated", None)
    return FetchedTranscriptData(
        segments=segments,
        language=_clean_optional_text(getattr(raw_segments, "language", None)),
        language_code=_clean_optional_text(getattr(raw_segments, "language_code", None)),
        is_generated=raw_generated if isinstance(raw_generated, bool) else None,
    )


def _fetch_segments_for_video_id(
    cleaned_video_id: str,
    languages: Sequence[str],
) -> list[TranscriptSegment]:
    return list(_fetch_transcript_data_for_video_id(cleaned_video_id, languages).segments)


def fetch_transcript_with_metadata(
    video_id: str,
    settings: Settings | None = None,
    *,
    languages: Sequence[str] | None = None,
    supadata_quota_gate: Any = None,
) -> FetchedTranscriptData:
    """Fetch timestamped segments and track metadata in a single YouTube transcript call."""
    canonical_video_id = extract_video_id(video_id)
    target_languages = (
        languages
        if languages is not None
        else (settings.transcript_languages if settings is not None else TRANSCRIPT_LANGUAGES)
    )
    resolved_supadata = (
        settings.supadata_api_key
        if settings is not None and settings.supadata_api_key is not None
        else None
    )
    return _fetch_transcript_data_for_video_id(
        canonical_video_id,
        target_languages,
        supadata_api_key=resolved_supadata,
        supadata_quota_gate=supadata_quota_gate,
    )


def fetch_transcript_segments(
    video_id: str,
    settings: Settings | None = None,
    *,
    languages: Sequence[str] | None = None,
) -> list[TranscriptSegment]:
    """Fetch timestamped YouTube transcript segments for a URL or 11-character ID."""
    return list(
        fetch_transcript_with_metadata(
            video_id=video_id,
            settings=settings,
            languages=languages,
        ).segments
    )


def fetch_transcript(
    video_id: str,
    languages: Sequence[str] = TRANSCRIPT_LANGUAGES,
) -> str:
    """Fetch and concatenate the English YouTube transcript into plain text."""
    if not isinstance(video_id, str) or not video_id.strip():
        raise ValueError("YouTube video ID must not be empty.")

    cleaned_video_id = video_id.strip()
    if "://" in cleaned_video_id or "/" in cleaned_video_id or "." in cleaned_video_id:
        cleaned_video_id = extract_video_id(cleaned_video_id)

    segments = _fetch_segments_for_video_id(cleaned_video_id, languages)
    return " ".join(segment.text for segment in segments)

