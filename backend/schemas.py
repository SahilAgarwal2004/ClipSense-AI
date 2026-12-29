"""Pydantic request and response schemas for the ClipSense web API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from backend.auth import AuthKind, AuthMode, validate_byok_api_key
from backend.rate_limit import get_request_limits
from services.clipsense.metadata import MetadataAvailabilityStatus
from services.clipsense.timestamp_grounding import TimestampStatus
from services.clipsense.transcript import TranscriptAvailabilityStatus

JobStatus = Literal["queued", "processing", "completed", "failed"]
SummaryStatus = Literal["pending", "completed", "failed"]
HistoryStatus = Literal["committed", "not_requested"]


class AuthLoginRequest(BaseModel):
    """Passphrase submission payload for POST /api/auth/login."""

    passphrase: str = Field(..., min_length=1, repr=False)

    @field_validator("passphrase")
    @classmethod
    def _validate_passphrase_length(cls, value: str) -> str:
        max_chars = get_request_limits().max_passphrase_chars
        if len(value) > max_chars:
            raise ValueError(f"Passphrase must not exceed {max_chars} characters.")
        return value


class AuthSessionResponse(BaseModel):
    """Non-secret authentication status payload returned by session endpoints."""

    authenticated: bool
    configured: bool
    auth_mode: AuthMode = "public_demo"
    auth_kind: AuthKind | None = None
    expires_at: str | None = None


class AuthLogoutResponse(BaseModel):
    """Logout confirmation payload returned by POST /api/auth/logout."""

    authenticated: Literal[False] = False
    message: str


class ByokCredentialRequest(BaseModel):
    """Visitor Gemini API key payload for PUT /api/auth/byok (offline-validated only)."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    api_key: StrictStr = Field(..., repr=False)

    @field_validator("api_key")
    @classmethod
    def _validate_api_key(cls, value: str) -> str:
        return validate_byok_api_key(value)


class ByokCredentialStatusResponse(BaseModel):
    """Non-secret BYOK credential status payload returned by /api/auth/byok endpoints."""

    has_key: bool
    key_version: int = Field(ge=0)
    updated_at: str | None = None


class QuotaDimensionResponse(BaseModel):
    """Safe, non-secret status for one applicable Gemini quota dimension."""

    dimension: Literal[
        "session_ingest",
        "session_question",
        "ip_ingest",
        "ip_question",
    ]
    scope: Literal["session", "ip"]
    reset_policy: Literal["session", "rolling_window"]
    limit: int = Field(ge=1)
    used: int = Field(ge=0)
    reserved: int = Field(ge=0)
    remaining: int = Field(ge=0)
    exhausted: bool
    window_seconds: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    retry_after_seconds: int | None = Field(default=None, ge=1)


class QuotaOperationAllowanceResponse(BaseModel):
    """Combined non-secret allowance view for one logical Gemini operation."""

    allowed: bool
    remaining: int = Field(ge=0)
    blocking_reason: str | None = None
    retry_after_seconds: int | None = Field(default=None, ge=1)
    dimensions: list[QuotaDimensionResponse] = Field(default_factory=list)


class QuotaInfoResponse(BaseModel):
    """Read-only non-secret Gemini quota snapshot returned by GET /api/quota."""

    auth_kind: AuthKind
    credential_source: Literal["server", "visitor"]
    tier_a_applies: bool
    ingest: QuotaOperationAllowanceResponse
    question: QuotaOperationAllowanceResponse


class HealthResponse(BaseModel):
    """Service readiness metadata returned by GET /api/health."""

    status: Literal["ok"]
    service: str
    chat_model: str
    embedding_model: str
    active_jobs: int = Field(ge=0)
    persistence_notice: str


class ProcessVideoRequest(BaseModel):
    """Payload to start transcript indexing and summarization for a YouTube video."""

    url: str = Field(..., description="YouTube video URL or 11-character video ID.")

    @field_validator("url")
    @classmethod
    def _validate_url_length(cls, value: str) -> str:
        max_chars = get_request_limits().max_video_url_chars
        if len(value) > max_chars:
            raise ValueError(
                f"Video URL or ID must not exceed {max_chars} characters."
            )
        return value


class ProcessVideoResponse(BaseModel):
    """Immediate acceptance payload returned by POST /api/videos."""

    job_id: str
    video_id: str
    status: JobStatus
    stage: str
    stage_label: str
    message: str


class SummaryCoverageResponse(BaseModel):
    """Non-sensitive transcript coverage metrics for a generated video summary."""

    total_chars: int = Field(ge=0)
    represented_chars: int = Field(ge=0)
    is_sampled: bool
    window_count: int = Field(ge=0)
    coverage_ratio: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    coverage_notice: str


class VideoMetadataResponse(BaseModel):
    """Best-effort validated YouTube video metadata for workspace identity display."""

    metadata_status: MetadataAvailabilityStatus = "unavailable"
    title: str | None = None
    channel_name: str | None = None
    channel_url: str | None = None
    thumbnail_url: str | None = None


class VideoStatusResponse(BaseModel):
    """Progress, summary, or failure details returned by GET /api/videos/{job_id}/status."""

    job_id: str
    video_id: str
    status: JobStatus
    stage: str
    stage_label: str
    completed_stages: list[str]
    summary: str | None = None
    summary_coverage: SummaryCoverageResponse | None = None
    summary_status: SummaryStatus = "pending"
    summary_error: str | None = None
    metadata: VideoMetadataResponse | None = None
    error: str | None = None
    error_code: str | None = None
    created_at: str
    updated_at: str


class ChatTurnSchema(BaseModel):
    """Single prior conversation turn supplied in a chat request."""

    role: Literal["user", "assistant"]
    content: str

    @field_validator("content")
    @classmethod
    def _validate_content_length(cls, value: str) -> str:
        max_chars = get_request_limits().max_chat_turn_chars
        if len(value) > max_chars:
            raise ValueError(
                f"History message content must not exceed {max_chars} characters."
            )
        return value


class ChatRequest(BaseModel):
    """Question payload for POST /api/videos/{job_id}/chat."""

    question: str = Field(..., description="Question grounded in the indexed video transcript.")
    history: list[ChatTurnSchema] | None = None
    use_session_history: bool = True

    @field_validator("question")
    @classmethod
    def _validate_question_length(cls, value: str) -> str:
        max_chars = get_request_limits().max_chat_question_chars
        if len(value) > max_chars:
            raise ValueError(
                f"Question must not exceed {max_chars} characters."
            )
        return value

    @model_validator(mode="after")
    def _validate_history_bounds(self) -> ChatRequest:
        if not self.history:
            return self
        limits = get_request_limits()
        if len(self.history) > limits.max_chat_history_items:
            raise ValueError(
                f"History must not contain more than {limits.max_chat_history_items} items."
            )
        total_chars = sum(len(turn.content) for turn in self.history)
        if total_chars > limits.max_chat_history_chars:
            raise ValueError(
                f"Total chat history length must not exceed {limits.max_chat_history_chars} characters."
            )
        return self


class RetrievedSourceResponse(BaseModel):
    """Structured transcript source reference backing a RAG chat answer."""

    rank: int = Field(ge=1)
    chunk_id: int | None = Field(default=None, ge=0)
    video_id: str | None = None
    start_seconds: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    end_seconds: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    timestamp_status: TimestampStatus
    url: str | None = None
    snippet: str
    char_start: int | None = Field(default=None, ge=0)
    char_end: int | None = Field(default=None, ge=0)
    alignment_note: str | None = None


class ChatResponse(BaseModel):
    """Answer payload returned by POST /api/videos/{job_id}/chat."""

    job_id: str
    video_id: str
    question: str
    answer: str
    sources: list[RetrievedSourceResponse] = Field(default_factory=list)
    source_basis: Literal["retrieved_context"] = "retrieved_context"
    is_abstention: bool = False
    history_turns_used: int = Field(default=0, ge=0)
    history_status: HistoryStatus = "not_requested"


class ChatResetResponse(BaseModel):
    """Response payload returned by POST /api/videos/{job_id}/chat/reset."""

    job_id: str
    video_id: str
    cleared_turns: int = Field(ge=0)
    message: str


class TranscriptSegmentResponse(BaseModel):
    """Single original transcript segment with optional non-fabricated timing."""

    index: int = Field(ge=0)
    text: str
    start_seconds: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    end_seconds: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)


class TranscriptResponse(BaseModel):
    """Retained original transcript payload returned by GET /api/videos/{job_id}/transcript."""

    job_id: str
    video_id: str
    transcript_status: TranscriptAvailabilityStatus
    language: str | None = None
    language_code: str | None = None
    is_generated: bool | None = None
    total_segments: int = Field(ge=0)
    transcript_end_seconds: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    segments: list[TranscriptSegmentResponse] = Field(default_factory=list)

