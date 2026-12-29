"""In-memory background job manager for ClipSense video indexing and Q&A."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hmac
import inspect
import logging
import math
import sys
import threading
import time
from typing import Any, Literal
from uuid import uuid4
import weakref

from langchain_core.runnables import Runnable

from services.clipsense.config import (
    ConfigurationError,
    LLM_MODEL,
    RuntimeSettings,
    Settings,
    load_config,
    load_runtime_config,
)
from services.clipsense.conversation import (
    ChatTurn,
    normalize_chat_history,
    normalize_question,
)
from services.clipsense.errors import (
    GEMINI_API_EXCEPTIONS,
    EmptyLLMResponseError,
    GeminiAPIError,
    GeminiAuthError,
    extract_secret_values,
    redact_secrets,
    to_gemini_api_error,
)
from services.clipsense.metadata import VideoMetadata, fetch_video_metadata
import services.clipsense.pipeline as pipeline_module
from services.clipsense.pipeline import (
    RetainedTranscript,
    build_rag_pipeline_with_stages,
    build_retained_transcript,
)
from services.clipsense.prompts import AUTO_SUMMARY_INSTRUCTION as AUTO_SUMMARY_PROMPT
from services.clipsense.qa_chain import (
    ClientLifecycleError,
    PreparedChatStream,
    _get_bound_async_loop,
    close_operation_client_async,
    close_operation_client_sync,
)
from services.clipsense.summarization import SummaryCoverage
from services.clipsense.timestamp_grounding import (
    RetrievedSource,
    detect_answer_abstention,
    sanitize_retrieved_source,
)
from services.clipsense.transcript import TranscriptUnavailableError
from services.clipsense.url_utils import extract_video_id

from backend.execution_credentials import (
    CREDENTIAL_SOURCE_VISITOR,
    ExecutionAuthModeIncompatibleError,
    ExecutionAuthorization,
    ExecutionAuthorizationError,
    ExecutionCredentialSnapshot,
    ExecutionCredentialUnavailableError,
    ExecutionOwnershipMismatchError,
    ExecutionSessionUnavailableError,
    StaleExecutionAuthorizationError,
)
from backend.quota import (
    QuotaAccountingEngine,
    QuotaDimension,
    QuotaInspection,
    QuotaOperation,
    QuotaRejection,
    QuotaRejectionReason,
    QuotaReservation,
    QuotaSubject,
)
from backend.rate_limit import (
    DEFAULT_MAX_CONCURRENT_CHAT_GLOBAL,
    RateLimitExceededError,
    parse_env_int,
)
from backend.schemas import JobStatus, SummaryStatus

MAX_CONCURRENT_INGESTIONS_ENV = "CLIPSENSE_MAX_CONCURRENT_INGESTIONS"
MAX_PENDING_INGESTIONS_ENV = "CLIPSENSE_MAX_PENDING_INGESTIONS"
MAX_SESSION_ACTIVE_INGESTIONS_ENV = "CLIPSENSE_MAX_SESSION_ACTIVE_INGESTIONS"

DEFAULT_MAX_CONCURRENT_INGESTIONS = 2
DEFAULT_MAX_PENDING_INGESTIONS = 4
DEFAULT_MAX_SESSION_ACTIVE_INGESTIONS = 3
# Internal stream-resource safety ceiling derived from global concurrent chat capacity:
# covers all active/prepared streams plus bounded headroom for transiently pending cleanups.
DEFAULT_MAX_STREAM_RESOURCES = DEFAULT_MAX_CONCURRENT_CHAT_GLOBAL * 2
DEFAULT_STREAM_CLEANUP_PER_ITEM_TIMEOUT_SECONDS = 5.0
_logger = logging.getLogger(__name__)


class IngestionCapacityError(RateLimitExceededError):
    """Raised when ingestion queue depth or active concurrency capacity is exhausted."""

    def __init__(
        self,
        message: str = "Video processing queue is currently full. Please retry shortly.",
        *,
        retry_after_seconds: int = 10,
    ) -> None:
        super().__init__(
            message,
            retry_after_seconds=retry_after_seconds,
            code="ingestion_capacity_exceeded",
        )


class StreamCapacityError(RateLimitExceededError):
    """Raised when retained stream transport capacity is temporarily exhausted."""

    def __init__(
        self,
        message: str = (
            "Streaming capacity is temporarily full while pending resources finish closing. "
            "Please retry shortly."
        ),
        *,
        retry_after_seconds: int = 5,
    ) -> None:
        super().__init__(
            message,
            retry_after_seconds=retry_after_seconds,
            code="stream_capacity_exceeded",
        )


class QuotaAdmissionError(RuntimeError):
    """Safe sanitized error raised when quota admission, capacity, or commit denies execution."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        code: str,
        retry_after_seconds: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.retry_after_seconds = (
            max(1, int(retry_after_seconds))
            if retry_after_seconds is not None
            else None
        )


def resolve_effective_quota_blocking(
    inspection: QuotaInspection,
) -> tuple[QuotaRejectionReason | None, int | None]:
    """Prefer shared IP exhaustion when both session and IP limits are exhausted."""
    if inspection.has_remaining_allowance or inspection.blocking_reason is None:
        return None, None
    by_dim = {st.dimension: st for st in inspection.dimensions}
    if inspection.blocking_reason is QuotaRejectionReason.SESSION_INGEST_EXHAUSTED:
        ip_st = by_dim.get(QuotaDimension.IP_INGEST)
        if ip_st is not None and ip_st.exhausted:
            return QuotaRejectionReason.IP_INGEST_EXHAUSTED, ip_st.retry_after_seconds
    elif inspection.blocking_reason is QuotaRejectionReason.SESSION_QUESTION_EXHAUSTED:
        ip_st = by_dim.get(QuotaDimension.IP_QUESTION)
        if ip_st is not None and ip_st.exhausted:
            return QuotaRejectionReason.IP_QUESTION_EXHAUSTED, ip_st.retry_after_seconds
    return inspection.blocking_reason, inspection.retry_after_seconds


def quota_rejection_to_error(
    rejection: QuotaRejection,
    *,
    quota_engine: QuotaAccountingEngine | None = None,
    subject: QuotaSubject | None = None,
) -> QuotaAdmissionError:
    """Map a safe QuotaRejection to an HTTP/job QuotaAdmissionError without leaking identity."""
    reason = rejection.reason
    retry_after = rejection.retry_after_seconds

    # Avoid misleading BYOK hints when the shared IP dimension is also exhausted.
    if (
        quota_engine is not None
        and subject is not None
        and reason
        in (
            QuotaRejectionReason.SESSION_INGEST_EXHAUSTED,
            QuotaRejectionReason.SESSION_QUESTION_EXHAUSTED,
        )
    ):
        try:
            inspection = quota_engine.inspect(subject, rejection.operation)
            effective_reason, effective_retry = resolve_effective_quota_blocking(inspection)
            if effective_reason is not None:
                reason = effective_reason
                retry_after = effective_retry
        except Exception:
            pass

    if reason is QuotaRejectionReason.SESSION_INGEST_EXHAUSTED:
        return QuotaAdmissionError(
            "You have used the 1 free video included in this demo session. "
            "Add your own Gemini API key to continue (shared network limits still apply).",
            status_code=429,
            code=reason.value,
            retry_after_seconds=None,
        )
    if reason is QuotaRejectionReason.SESSION_QUESTION_EXHAUSTED:
        return QuotaAdmissionError(
            "You have used the 5 free questions included in this demo session. "
            "Add your own Gemini API key to continue (shared network limits still apply).",
            status_code=429,
            code=reason.value,
            retry_after_seconds=None,
        )
    if reason is QuotaRejectionReason.IP_INGEST_EXHAUSTED:
        return QuotaAdmissionError(
            "Daily video processing limit reached for this network (2 per rolling 24 hours).",
            status_code=429,
            code=reason.value,
            retry_after_seconds=retry_after,
        )
    if reason is QuotaRejectionReason.IP_QUESTION_EXHAUSTED:
        return QuotaAdmissionError(
            "Daily question limit reached for this network (10 per rolling 24 hours).",
            status_code=429,
            code=reason.value,
            retry_after_seconds=retry_after,
        )
    if reason is QuotaRejectionReason.SUPADATA_SESSION_EXHAUSTED:
        return QuotaAdmissionError(
            "Transcript fallback limit reached for this session (5 calls). "
            "Primary YouTube captions are still available when accessible.",
            status_code=429,
            code=reason.value,
            retry_after_seconds=None,
        )
    if reason is QuotaRejectionReason.SUPADATA_IP_EXHAUSTED:
        return QuotaAdmissionError(
            "Daily transcript fallback limit reached for this network (5 per rolling 24 hours). "
            "Primary YouTube captions are still available when accessible.",
            status_code=429,
            code=reason.value,
            retry_after_seconds=retry_after,
        )
    if reason is QuotaRejectionReason.SUPADATA_GLOBAL_EXHAUSTED:
        return QuotaAdmissionError(
            "Transcript fallback capacity is temporarily exhausted for today. "
            "Primary YouTube captions are still available when accessible.",
            status_code=429,
            code=reason.value,
            retry_after_seconds=retry_after,
        )
    if reason is QuotaRejectionReason.CAPACITY_EXHAUSTED:
        return QuotaAdmissionError(
            "Usage accounting capacity is temporarily full. Please try again shortly.",
            status_code=503,
            code=reason.value,
            retry_after_seconds=None,
        )
    return QuotaAdmissionError(
        "Usage quota is currently unavailable. Please try again shortly.",
        status_code=503,
        code="quota_unavailable",
        retry_after_seconds=None,
    )


def quota_reservation_unavailable_error() -> QuotaAdmissionError:
    """Return a distinct safe error when a reservation expired or became invalid pre-dispatch."""
    return QuotaAdmissionError(
        "Quota reservation expired or became unavailable before processing started. Please retry.",
        status_code=503,
        code="quota_reservation_unavailable",
        retry_after_seconds=None,
    )


class _OperationQuotaContext:
    """Thread-safe single-shot wrapper owning one reserved quota handle."""

    __slots__ = ("_engine", "_subject", "_reservation", "_lock", "_settled", "_committed")

    def __init__(
        self,
        engine: QuotaAccountingEngine,
        reservation: QuotaReservation,
        *,
        subject: QuotaSubject | None = None,
    ) -> None:
        self._engine = engine
        self._subject = subject
        self._reservation = reservation
        self._lock = threading.Lock()
        self._settled = False
        self._committed = False

    @property
    def engine(self) -> QuotaAccountingEngine:
        return self._engine

    @property
    def subject(self) -> QuotaSubject | None:
        return self._subject

    def ensure_still_active(self) -> None:
        """Verify the undispatched reservation is still active without consuming or committing it."""
        with self._lock:
            if self._settled:
                raise quota_reservation_unavailable_error()
        if not self._engine.is_reservation_active(self._reservation):
            raise quota_reservation_unavailable_error()

    def commit_once(self) -> None:
        """Commit strictly once immediately before the first provider dispatch."""
        with self._lock:
            if self._settled:
                # Never allow a duplicate commit (including already_committed) or released handle to dispatch.
                raise quota_reservation_unavailable_error()
            self._settled = True
        try:
            result = self._engine.commit(self._reservation)
        except BaseException:
            # Best-effort release prevents stranding a still-RESERVED slot if commit() raised
            # before transitioning; if commit() already succeeded, release() is a safe no-op.
            try:
                self._engine.release(self._reservation)
            except Exception:
                pass
            raise
        if not result.committed:
            raise quota_reservation_unavailable_error()
        with self._lock:
            self._committed = True

    def release_if_pending(self) -> bool:
        """Release the reservation safely if and only if commit() was never attempted."""
        with self._lock:
            if self._settled:
                return False
            self._settled = True
        result = self._engine.release(self._reservation)
        return result.released

    @property
    def is_committed(self) -> bool:
        with self._lock:
            return self._committed


class _SupadataQuotaLease:
    """Single-attempt pre-dispatch Supadata quota lease owned by one fallback HTTP call."""

    __slots__ = ("_supadata_ctx", "_pre_dispatch_check")

    def __init__(
        self,
        supadata_ctx: _OperationQuotaContext,
        pre_dispatch_check: Callable[[], None],
    ) -> None:
        self._supadata_ctx = supadata_ctx
        self._pre_dispatch_check = pre_dispatch_check

    def commit_before_dispatch(self) -> None:
        self._pre_dispatch_check()
        self._supadata_ctx.commit_once()

    def release(self) -> None:
        self._supadata_ctx.release_if_pending()


class _SupadataQuotaGate:
    """App-scoped-engine-backed quota gate passed from _run_job() into transcript fallback."""

    __slots__ = ("_engine", "_subject", "_pre_dispatch_check")

    def __init__(
        self,
        engine: QuotaAccountingEngine,
        subject: QuotaSubject,
        pre_dispatch_check: Callable[[], None],
    ) -> None:
        self._engine = engine
        self._subject = subject
        self._pre_dispatch_check = pre_dispatch_check

    def reserve(self) -> _SupadataQuotaLease:
        self._pre_dispatch_check()
        supadata_ctx = _reserve_quota_context(
            self._engine,
            self._subject,
            QuotaOperation.SUPADATA_FALLBACK,
        )
        assert supadata_ctx is not None
        return _SupadataQuotaLease(supadata_ctx, self._pre_dispatch_check)


def _reserve_quota_context(
    quota_engine: QuotaAccountingEngine | None,
    quota_subject: QuotaSubject | None,
    operation: QuotaOperation,
) -> _OperationQuotaContext | None:
    """Atomically reserve quota when an engine and subject are supplied, failing closed on denial."""
    if quota_engine is None:
        return None
    if quota_subject is None:
        raise QuotaAdmissionError(
            "Quota accounting subject is unavailable.",
            status_code=503,
            code="quota_unavailable",
            retry_after_seconds=None,
        )
    res = quota_engine.reserve(quota_subject, operation)
    if not res.admitted or res.reservation is None:
        if res.rejection is not None:
            raise quota_rejection_to_error(
                res.rejection,
                quota_engine=quota_engine,
                subject=quota_subject,
            )
        raise quota_reservation_unavailable_error()
    return _OperationQuotaContext(quota_engine, res.reservation, subject=quota_subject)

STAGE_ORDER: tuple[str, ...] = (
    "validating_video",
    "extracting_transcript",
    "generating_embeddings",
    "building_index",
    "preparing_assistant",
)

STAGE_LABELS: dict[str, str] = {
    "validating_video": "Validating video",
    "extracting_transcript": "Extracting transcript",
    "generating_embeddings": "Generating embeddings",
    "building_index": "Building knowledge index",
    "preparing_assistant": "Preparing AI assistant",
    "completed": "Ready",
    "failed": "Failed",
}


class VideoJobNotFoundError(KeyError):
    """Raised when a requested job ID is missing from the in-memory registry."""


class VideoJobNotReadyError(RuntimeError):
    """Raised when Q&A is requested for a job that has not completed successfully."""


class ChatInProgressError(RuntimeError):
    """Raised when another stateful chat turn is already in progress for a job session."""

    def __init__(
        self,
        message: str = (
            "Another chat turn is already in progress for this video session. "
            "Wait for it to finish or reset chat."
        ),
    ) -> None:
        super().__init__(message)


class ChatHistoryInvalidatedError(RuntimeError):
    """Raised when conversation state changed before a stateful turn could be saved."""

    def __init__(
        self,
        message: str = "Conversation state changed before this turn could be saved.",
    ) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class VideoJobSnapshot:
    """Thread-safe immutable snapshot of a video processing job."""

    job_id: str
    video_id: str
    status: JobStatus
    stage: str
    stage_label: str
    completed_stages: list[str]
    summary: str | None
    error: str | None
    created_at: str
    updated_at: str
    summary_coverage: SummaryCoverage | None = None
    summary_status: SummaryStatus = "pending"
    summary_error: str | None = None
    metadata: VideoMetadata | None = None
    error_code: str | None = None


@dataclass
class _VideoJob:
    """Internal mutable job state scoped to a single capability-identified session."""

    job_id: str
    video_id: str
    status: JobStatus
    stage: str
    stage_label: str
    completed_stages: list[str] = field(default_factory=list)
    summary: str | None = None
    summary_coverage: SummaryCoverage | None = None
    summary_status: SummaryStatus = "pending"
    summary_error: str | None = None
    metadata: VideoMetadata | None = None
    metadata_epoch: int = 0
    error: str | None = None
    error_code: str | None = None
    qa_chain: Runnable | None = field(default=None, repr=False)
    transcript_data: RetainedTranscript | None = field(default=None, repr=False)
    chat_history: list[ChatTurn] = field(default_factory=list)
    chat_epoch: int = 0
    owner_id: str | None = field(default=None, repr=False)
    active_chat_owner_token: str | None = field(default=None, repr=False)
    # Server-configured secrets registered per job for response/log redaction only.
    # Visitor-owned credentials must NEVER be added here; use operation-local secret context.
    secret_values: tuple[str, ...] = field(default=(), repr=False)
    created_at: str = field(default_factory=lambda: _utc_now_iso())
    updated_at: str = field(default_factory=lambda: _utc_now_iso())


@dataclass(frozen=True)
class PreparedJobStream:
    """Prepared per-job stream payload bridging pre-stream retrieval and async SSE delivery."""

    job_id: str
    job_ref: _VideoJob = field(repr=False)
    video_id: str
    cleaned_question: str
    request_epoch: int
    should_commit_history: bool
    sources: tuple[RetrievedSource, ...]
    history_turns_used: int
    secrets: tuple[str, ...] = field(default=(), repr=False)
    prepared_stream: PreparedChatStream | None = field(default=None, repr=False)
    fallback_answer: str | None = None
    owner_token: str | None = field(default=None, repr=False)
    stream_cleanup_token: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ServerSecretBundle:
    """Explicit server-configured secret container separating server keys from visitor credentials."""

    values: tuple[str, ...] = field(default=(), repr=False)

    @classmethod
    def from_settings(cls, settings: Settings) -> ServerSecretBundle:
        """Build a manager-registrable secret bundle strictly from an explicit server Settings instance."""
        if not isinstance(settings, Settings):
            raise TypeError(
                "ServerSecretBundle.from_settings requires a validated server Settings instance."
            )
        return cls(
            values=tuple(
                extract_secret_values(
                    getattr(settings, "gemini_api_key", None),
                    getattr(settings, "supadata_api_key", None),
                )
            )
        )

    @classmethod
    def from_runtime_settings(cls, settings: RuntimeSettings) -> ServerSecretBundle:
        """Build a server secret bundle containing strictly server-managed Supadata credentials."""
        if not isinstance(settings, RuntimeSettings):
            raise TypeError(
                "ServerSecretBundle.from_runtime_settings requires a validated RuntimeSettings instance."
            )
        raw_supadata = getattr(settings, "supadata_api_key", None)
        cleaned = raw_supadata.strip() if isinstance(raw_supadata, str) else ""
        return cls(values=(cleaned,) if cleaned else ())


@dataclass
class _RegisteredStreamResource:
    """Tracks prepared, active, and cleanup-pending stream lifecycle and owned SDK resources."""

    token: str
    job_id: str
    job_ref: _VideoJob | None
    owner_token: str | None
    llm: Any
    state: Literal["prepared", "active", "cleanup_pending"] = "prepared"
    cancellation_event: threading.Event | None = None
    active_task: asyncio.Task[Any] | None = None
    active_loop: asyncio.AbstractEventLoop | None = None
    done_event: threading.Event = field(default_factory=threading.Event)
    permit: Any | None = None
    closing_count: int = 0
    cleanup_failure_count: int = 0


def _finalize_stream_cleanup(
    manager_ref: weakref.ref[VideoJobManager],
    cleanup_token: str,
    close_hook: Callable[[], None],
) -> None:
    manager = manager_ref()
    if manager is not None:
        try:
            manager.release_stream_resources(
                stream_cleanup_token=cleanup_token,
                suppress_errors=True,
            )
        except Exception:
            pass
        return
    try:
        close_hook()
    except Exception:
        pass


def _release_pipeline_summary_resources(qa_chain: Any) -> None:
    """Release summary closure references on a pipeline when supported."""
    release_fn = getattr(qa_chain, "release_summary_resources", None)
    if callable(release_fn):
        release_fn()


def _extract_pipeline_transcript(qa_chain: Any, video_id: str) -> RetainedTranscript:
    raw = getattr(qa_chain, "transcript_data", None)
    release_tx = getattr(qa_chain, "release_transcript_resources", None)
    if callable(release_tx):
        release_tx()
    if isinstance(raw, RetainedTranscript):
        return raw
    return build_retained_transcript(video_id=video_id)


def _clear_job_resources(job: _VideoJob) -> None:
    """Drop heavy pipeline, summary, transcript, metadata, and conversation references held by a job entry."""
    job.qa_chain = None
    job.transcript_data = None
    job.summary = None
    job.summary_coverage = None
    job.metadata = None
    job.metadata_epoch += 1
    job.chat_history.clear()
    job.chat_epoch += 1
    job.active_chat_owner_token = None
    job.secret_values = ()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_summary_coverage(raw_coverage: Any) -> SummaryCoverage | None:
    if raw_coverage is None:
        return None
    total_chars = getattr(raw_coverage, "total_chars", None)
    represented_chars = getattr(raw_coverage, "represented_chars", None)
    is_sampled = getattr(raw_coverage, "is_sampled", None)
    window_count = getattr(raw_coverage, "window_count", None)
    coverage_ratio = getattr(raw_coverage, "coverage_ratio", None)
    coverage_notice = getattr(raw_coverage, "coverage_notice", None)

    if (
        isinstance(total_chars, bool)
        or not isinstance(total_chars, int)
        or total_chars < 0
        or isinstance(represented_chars, bool)
        or not isinstance(represented_chars, int)
        or represented_chars < 0
        or not isinstance(is_sampled, bool)
        or isinstance(window_count, bool)
        or not isinstance(window_count, int)
        or window_count < 0
        or not isinstance(coverage_notice, str)
    ):
        return None

    if (
        not isinstance(coverage_ratio, bool)
        and isinstance(coverage_ratio, (int, float))
        and math.isfinite(float(coverage_ratio))
    ):
        ratio_val = min(1.0, max(0.0, float(coverage_ratio)))
    elif total_chars > 0:
        ratio_val = min(1.0, max(0.0, represented_chars / total_chars))
    else:
        ratio_val = 0.0

    return SummaryCoverage(
        total_chars=total_chars,
        represented_chars=represented_chars,
        is_sampled=is_sampled,
        window_count=window_count,
        coverage_ratio=ratio_val,
        coverage_notice=coverage_notice,
    )


_UNSET = object()


def _extract_grounded_response(
    grounded: Any,
    video_id: str,
) -> tuple[str, list[RetrievedSource], bool]:
    """Normalize a GroundedAnswer-like object into sanitized text, sources, and abstention."""
    answer_text = str(getattr(grounded, "answer", grounded))
    raw_sources = getattr(grounded, "sources", ()) or ()
    sources = [
        sanitize_retrieved_source(src, default_video_id=video_id)
        for src in raw_sources
    ]
    raw_abstention = getattr(grounded, "is_abstention", None)
    is_abstention = (
        raw_abstention
        if isinstance(raw_abstention, bool)
        else detect_answer_abstention(answer_text)
    )
    return answer_text, sources, is_abstention


def _resolve_effective_history(
    explicit_history: tuple[ChatTurn, ...] | None,
    session_history: Sequence[ChatTurn],
    use_session_history: bool,
) -> tuple[ChatTurn, ...]:
    if explicit_history is not None:
        return explicit_history
    if use_session_history:
        return normalize_chat_history(session_history)
    return ()


def _redact_gemini_error(
    exc: GeminiAPIError,
    secrets: Sequence[str],
    *,
    is_visitor: bool | None = None,
    operation: str = "chat generation",
) -> GeminiAPIError:
    if isinstance(exc, GeminiAuthError) and is_visitor is False:
        rebuilt_auth = GeminiAuthError(
            _format_provider_error_for_source(
                exc,
                operation=operation,
                is_visitor=False,
                secrets=secrets,
            )
        )
        rebuilt_auth.__cause__ = exc.__cause__
        return rebuilt_auth
    if not secrets:
        return exc
    sanitized = redact_secrets(str(exc), secrets)
    if sanitized == str(exc):
        return exc
    try:
        rebuilt = type(exc)(sanitized)
    except Exception:
        rebuilt = GeminiAPIError(sanitized)
    rebuilt.__cause__ = exc.__cause__
    return rebuilt


def _run_qa_chain_sync(
    qa_chain: Runnable,
    video_id: str,
    cleaned_question: str,
    effective_history: Sequence[ChatTurn],
    secrets: Sequence[str],
    *,
    embeddings: Any = None,
    llm: Any = None,
    llm_factory: Callable[[], Runnable[Any, Any]] | None = None,
    before_embedding_dispatch: Callable[[], None] | None = None,
    before_llm_dispatch: Callable[[], None] | None = None,
    require_visitor_hooks: bool = False,
) -> tuple[str, list[RetrievedSource], bool, int]:
    """Execute a single synchronous QA pass over decoupled, conversational, or legacy chains."""
    chat_with_sources_fn = getattr(qa_chain, "chat_with_sources", None)
    invoke_with_sources_fn = getattr(qa_chain, "invoke_with_sources", None)
    requires_deps = getattr(qa_chain, "requires_operation_dependencies", False) is True
    supports_conversational = (
        bool(effective_history)
        and callable(chat_with_sources_fn)
        and (requires_deps or getattr(qa_chain, "conversational_qa_chain", _UNSET) is not None)
    )
    history_turns_used = len(effective_history) if supports_conversational else 0

    def _dep_kwargs(fn: Callable[..., object]) -> dict[str, Any]:
        dep_kwargs: dict[str, Any] = {"embeddings": embeddings, "llm": llm}
        optional_hooks: tuple[tuple[str, Any], ...] = (
            ("llm_factory", llm_factory),
            ("before_embedding_dispatch", before_embedding_dispatch),
            ("before_llm_dispatch", before_llm_dispatch),
        )
        for name, value in optional_hooks:
            if value is None:
                continue
            if _supports_kwarg(fn, name):
                dep_kwargs[name] = value
            elif require_visitor_hooks:
                raise ExecutionCredentialUnavailableError(
                    "Decoupled Q&A authorization is unavailable for visitor credentials."
                )
        if _supports_kwarg(fn, "extra_secrets"):
            dep_kwargs["extra_secrets"] = tuple(secrets)
        return dep_kwargs

    try:
        if supports_conversational:
            assert callable(chat_with_sources_fn)
            if requires_deps:
                grounded = chat_with_sources_fn(
                    cleaned_question,
                    history=effective_history,
                    **_dep_kwargs(chat_with_sources_fn),
                )
            else:
                grounded = chat_with_sources_fn(cleaned_question, history=effective_history)
            answer_text, sources, is_abstention = _extract_grounded_response(
                grounded,
                video_id,
            )
        elif callable(invoke_with_sources_fn):
            if requires_deps:
                grounded = invoke_with_sources_fn(
                    cleaned_question,
                    **_dep_kwargs(invoke_with_sources_fn),
                )
            else:
                grounded = invoke_with_sources_fn(cleaned_question)
            answer_text, sources, is_abstention = _extract_grounded_response(
                grounded,
                video_id,
            )
        else:
            answer_text = str(qa_chain.invoke(cleaned_question))
            sources = []
            is_abstention = detect_answer_abstention(answer_text)
    except GeminiAPIError:
        raise
    except GEMINI_API_EXCEPTIONS as exc:
        raise to_gemini_api_error(exc, "chat generation", secrets) from exc

    return answer_text, sources, is_abstention, history_turns_used


def _supports_kwarg(fn: Callable[..., object], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


def _safe_auth_error_message(
    exc: ExecutionAuthorizationError,
    *,
    operation: str,
) -> str:
    if isinstance(exc, StaleExecutionAuthorizationError):
        return (
            f"Credential state changed before {operation} could start. "
            "Please retry with your current session settings."
        )
    if isinstance(exc, ExecutionSessionUnavailableError):
        return (
            f"Your session expired or became unavailable before {operation} could start. "
            "Please start a new session and retry."
        )
    if isinstance(exc, ExecutionAuthModeIncompatibleError):
        return f"Authentication mode changed before {operation} could start."
    if isinstance(exc, ExecutionOwnershipMismatchError):
        return f"Operation authorization could not be verified before {operation}."
    if isinstance(exc, ExecutionCredentialUnavailableError):
        return f"Required credential state was unavailable before {operation} could start."
    return f"Operation authorization failed before {operation} could start."


def _format_provider_error_for_source(
    exc: BaseException,
    *,
    operation: str,
    is_visitor: bool,
    secrets: Sequence[str],
) -> str:
    if isinstance(exc, GeminiAuthError) and not is_visitor:
        return (
            f"The server's Google Gemini credential was rejected during {operation}. "
            "Please try again later."
        )
    return redact_secrets(str(exc), secrets) or f"{operation.capitalize()} failed."


def _disabled_metadata_fetcher(_video_id: str) -> VideoMetadata:
    return VideoMetadata(metadata_status="unavailable")


class VideoJobManager:
    """Coordinates non-blocking video indexing jobs and holds active RAG chains.

    Session isolation boundary:
    Each ``job_id`` represents an independent, capability-scoped in-memory session
    isolated from other jobs (including jobs targeting the same ``video_id``).
    Conversation turns are guarded by ``chat_epoch`` so resets, evictions, and
    shutdowns invalidate any in-flight sync or streaming Q&A turn.
    """

    def __init__(
        self,
        *,
        pipeline_builder: Callable[..., Runnable] = build_rag_pipeline_with_stages,
        config_loader: Callable[[], Settings] = load_config,
        runtime_config_loader: Callable[[], RuntimeSettings] | None = None,
        credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None = None,
        quota_engine: QuotaAccountingEngine | None = None,
        executor: Executor | None = None,
        metadata_fetcher: Callable[[str], VideoMetadata] | None = None,
        metadata_executor: Executor | None = None,
        summary_prompt: str = AUTO_SUMMARY_PROMPT,
        max_jobs: int = 25,
        chat_model: str | None = None,
        max_concurrent_ingestions: int | None = None,
        max_pending_ingestions: int | None = None,
        max_session_active_ingestions: int | None = None,
        max_stream_resources: int | None = None,
    ) -> None:
        self._pipeline_builder = pipeline_builder
        self._config_loader = config_loader
        self._runtime_config_loader: Callable[[], RuntimeSettings] = (
            runtime_config_loader if runtime_config_loader is not None else load_runtime_config
        )
        self._credential_resolver = credential_resolver
        self._quota_engine = quota_engine
        self._summary_prompt = summary_prompt
        self._max_jobs = max(1, max_jobs)
        self._explicit_max_concurrent_ingestions = max_concurrent_ingestions
        self._explicit_max_pending_ingestions = max_pending_ingestions
        self._explicit_max_session_active_ingestions = max_session_active_ingestions
        if max_stream_resources is None:
            self._max_stream_resources = DEFAULT_MAX_STREAM_RESOURCES
        else:
            if isinstance(max_stream_resources, bool) or not isinstance(max_stream_resources, int):
                raise ValueError("max_stream_resources must be a positive integer.")
            if max_stream_resources < 1:
                raise ValueError("max_stream_resources must be a positive integer.")
            self._max_stream_resources = max_stream_resources
        cleaned_chat_model = chat_model.strip() if isinstance(chat_model, str) and chat_model.strip() else None
        self._chat_model = cleaned_chat_model
        initial_workers = self.max_concurrent_ingestions
        self._concurrency_semaphore = threading.BoundedSemaphore(initial_workers)
        self._owns_executor = executor is None
        self._executor: Executor = (
            executor
            if executor is not None
            else ThreadPoolExecutor(
                max_workers=initial_workers,
                thread_name_prefix="clipsense-job",
            )
        )
        # Keep mocked/deferred unit tests isolated from live network metadata lookups
        # unless metadata_fetcher is explicitly injected or true production defaults are active.
        is_production_defaults = (
            pipeline_builder is build_rag_pipeline_with_stages and config_loader is load_config
        )
        if metadata_fetcher is not None:
            self._metadata_fetcher: Callable[[str], VideoMetadata] = metadata_fetcher
            self._metadata_enabled = True
        elif is_production_defaults and executor is None:
            self._metadata_fetcher = fetch_video_metadata
            self._metadata_enabled = True
        else:
            self._metadata_fetcher = _disabled_metadata_fetcher
            self._metadata_enabled = False
        self._owns_metadata_executor = metadata_executor is None
        self._metadata_executor: Executor | None = (
            metadata_executor
            if metadata_executor is not None
            else (
                ThreadPoolExecutor(max_workers=2, thread_name_prefix="clipsense-meta")
                if self._metadata_enabled
                else None
            )
        )
        self._lock = threading.Lock()
        self._jobs: dict[str, _VideoJob] = {}
        # Transient per-job resolver callables popped on worker start, failure, or shutdown.
        self._job_resolvers: dict[
            str, Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot]
        ] = {}
        # Transient per-job quota reservation contexts popped on worker start, failure, or shutdown.
        self._job_quotas: dict[str, _OperationQuotaContext] = {}
        # Manager-wide redaction set strictly for server-configured secrets.
        # Visitor-owned credentials must NEVER be placed in this collection.
        self._configured_secrets: set[str] = set()
        self._stream_cleanup_hooks: dict[str, Callable[[], None]] = {}
        self._stream_resources: dict[str, _RegisteredStreamResource] = {}
        self._reserved_stream_slots = 0
        self._shutdown_called = False
        self._ashutdown_task: asyncio.Task[None] | None = None
        self._ashutdown_loop: asyncio.AbstractEventLoop | None = None
        self._ashutdown_complete = False

    @property
    def max_concurrent_ingestions(self) -> int:
        if self._explicit_max_concurrent_ingestions is not None:
            return max(1, self._explicit_max_concurrent_ingestions)
        return parse_env_int(
            MAX_CONCURRENT_INGESTIONS_ENV,
            DEFAULT_MAX_CONCURRENT_INGESTIONS,
            min_value=1,
            max_value=16,
        )

    @property
    def max_pending_ingestions(self) -> int:
        if self._explicit_max_pending_ingestions is not None:
            return max(0, self._explicit_max_pending_ingestions)
        return parse_env_int(
            MAX_PENDING_INGESTIONS_ENV,
            DEFAULT_MAX_PENDING_INGESTIONS,
            min_value=0,
            max_value=64,
        )

    @property
    def max_session_active_ingestions(self) -> int:
        if self._explicit_max_session_active_ingestions is not None:
            return max(1, self._explicit_max_session_active_ingestions)
        return parse_env_int(
            MAX_SESSION_ACTIVE_INGESTIONS_ENV,
            DEFAULT_MAX_SESSION_ACTIVE_INGESTIONS,
            min_value=1,
            max_value=32,
        )

    @property
    def chat_model(self) -> str:
        """Return application-level configured chat model without loading .env or models."""
        return self._chat_model if self._chat_model is not None else LLM_MODEL

    def _shutdown_executors(self) -> None:
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)
        if self._owns_metadata_executor and self._metadata_executor is not None:
            self._metadata_executor.shutdown(wait=False, cancel_futures=True)

    def _clear_jobs_locked(self) -> list[_OperationQuotaContext]:
        released_quotas: list[_OperationQuotaContext] = []
        for existing_id, existing_job in list(self._jobs.items()):
            if existing_job.status in {"queued", "failed"}:
                _clear_job_resources(existing_job)
                del self._jobs[existing_id]
                self._job_resolvers.pop(existing_id, None)
                qctx = self._job_quotas.pop(existing_id, None)
                if qctx is not None:
                    released_quotas.append(qctx)
            elif existing_job.status == "completed":
                _clear_job_resources(existing_job)
                self._job_resolvers.pop(existing_id, None)
                qctx = self._job_quotas.pop(existing_id, None)
                if qctx is not None:
                    released_quotas.append(qctx)
        self._job_resolvers.clear()
        released_quotas.extend(self._job_quotas.values())
        self._job_quotas.clear()
        return released_quotas

    def _unregister_stream_record(self, token: str, rec: _RegisteredStreamResource) -> bool:
        """Remove a stream record only if it is still the registered instance for token."""
        with self._lock:
            if self._stream_resources.get(token) is rec:
                self._stream_resources.pop(token, None)
                self._stream_cleanup_hooks.pop(token, None)
                return True
            return False

    def _release_stream_record_logical_state(
        self,
        rec: _RegisteredStreamResource,
        *,
        mark_cleanup_pending: bool = False,
        running_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        """Mark stream exited, release turn/permit idempotently, and drop heavy references."""
        rec.done_event.set()
        with self._lock:
            job_ref = rec.job_ref
            owner_token = rec.owner_token
            permit = rec.permit
            rec.job_ref = None
            rec.owner_token = None
            rec.permit = None
            rec.cancellation_event = None
            rec.active_task = None
            if mark_cleanup_pending:
                rec.state = "cleanup_pending"
                if rec.active_loop is None and running_loop is not None:
                    rec.active_loop = running_loop
        if job_ref is not None:
            self.release_chat_turn(rec.job_id, job_ref, owner_token)
        if permit is not None:
            try:
                permit.release()
            except Exception:
                pass

    def _is_loop_compatible_for_async_close(
        self,
        rec: _RegisteredStreamResource,
        running_loop: asyncio.AbstractEventLoop,
    ) -> bool:
        """Return True when rec.llm is unbound or owned by running_loop."""
        bound_loop = _get_bound_async_loop(rec.llm)
        if bound_loop is not None:
            return bound_loop is running_loop
        return rec.active_loop is None or rec.active_loop is running_loop

    def stream_resource_counts(self) -> dict[str, int]:
        """Return snapshot counts of registered stream states and in-flight reservations."""
        with self._lock:
            prepared = 0
            active = 0
            cleanup_pending = 0
            closing = 0
            for rec in self._stream_resources.values():
                if rec.state == "prepared":
                    prepared += 1
                elif rec.state == "active":
                    active += 1
                elif rec.state == "cleanup_pending":
                    cleanup_pending += 1
                if rec.closing_count > 0:
                    closing += 1
            return {
                "total": len(self._stream_resources),
                "hooks": len(self._stream_cleanup_hooks),
                "prepared": prepared,
                "active": active,
                "cleanup_pending": cleanup_pending,
                "closing": closing,
                "reserved": self._reserved_stream_slots,
                "limit": self._max_stream_resources,
            }

    @property
    def max_stream_resources(self) -> int:
        """Return the internal upper bound on retained stream resources and reservations."""
        return self._max_stream_resources

    async def aclose_pending_streams(
        self,
        *,
        per_item_timeout: float = DEFAULT_STREAM_CLEANUP_PER_ITEM_TIMEOUT_SECONDS,
    ) -> int:
        """Retry async closure strictly for exited cleanup_pending records on a compatible loop."""
        if (
            isinstance(per_item_timeout, bool)
            or not isinstance(per_item_timeout, (int, float))
            or not math.isfinite(float(per_item_timeout))
            or float(per_item_timeout) <= 0.0
        ):
            raise ValueError("per_item_timeout must be a finite number greater than 0.")
        timeout_val = float(per_item_timeout)
        running_loop = asyncio.get_running_loop()

        with self._lock:
            candidate_snapshot = [
                rec
                for rec in self._stream_resources.values()
                if rec.state == "cleanup_pending" and rec.closing_count == 0
            ]

        closed_count = 0
        for rec in candidate_snapshot:
            with self._lock:
                if (
                    self._stream_resources.get(rec.token) is not rec
                    or rec.state != "cleanup_pending"
                    or rec.closing_count > 0
                ):
                    continue
                if not self._is_loop_compatible_for_async_close(rec, running_loop):
                    continue
                rec.closing_count += 1

            closed = False
            try:
                await asyncio.wait_for(
                    close_operation_client_async(rec.llm, suppress_errors=False),
                    timeout=timeout_val,
                )
                closed = True
            except asyncio.CancelledError:
                raise
            except (asyncio.TimeoutError, Exception) as exc:
                with self._lock:
                    rec.cleanup_failure_count += 1
                    failure_count = rec.cleanup_failure_count
                if failure_count == 1 or failure_count % 10 == 0:
                    _logger.warning(
                        "Pending stream transport cleanup failed (%s, attempt=%d); retaining for retry.",
                        exc.__class__.__name__,
                        failure_count,
                    )
            finally:
                with self._lock:
                    rec.closing_count = max(0, rec.closing_count - 1)
                if closed:
                    if self._unregister_stream_record(rec.token, rec):
                        closed_count += 1
        return closed_count

    def shutdown(self) -> None:
        """Stop accepting new work, release prepared/pending stream resources, and stop executors."""
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        with self._lock:
            if self._shutdown_called:
                return
            self._shutdown_called = True
            prepared_records = [
                rec
                for rec in self._stream_resources.values()
                if rec.state in {"prepared", "cleanup_pending"}
            ]
            pending_quotas = self._clear_jobs_locked()

        # Release queued undispatched quota reservations strictly outside self._lock.
        for qctx in pending_quotas:
            try:
                qctx.release_if_pending()
            except Exception:
                pass

        close_errors: list[BaseException] = []
        for rec in prepared_records:
            already_closing = False
            with self._lock:
                if rec.closing_count > 0:
                    already_closing = True
                else:
                    rec.closing_count += 1
            if already_closing:
                close_errors.append(
                    ClientLifecycleError(
                        "Stream transport cleanup is still in progress; await ashutdown()."
                    )
                )
                self._release_stream_record_logical_state(
                    rec,
                    mark_cleanup_pending=True,
                    running_loop=running_loop,
                )
                continue

            closed = False
            try:
                close_operation_client_sync(rec.llm, suppress_errors=False)
                closed = True
            except Exception as exc:
                close_errors.append(exc)
            finally:
                with self._lock:
                    rec.closing_count = max(0, rec.closing_count - 1)
                if closed:
                    self._unregister_stream_record(rec.token, rec)
                self._release_stream_record_logical_state(
                    rec,
                    mark_cleanup_pending=not closed,
                    running_loop=running_loop,
                )
        self._shutdown_executors()
        if close_errors:
            first_err = close_errors[0]
            if isinstance(first_err, ClientLifecycleError):
                raise first_err
            raise ClientLifecycleError(
                f"Failed to cleanly close prepared stream transports during shutdown: {first_err}"
            ) from first_err

    async def ashutdown(self, *, active_stream_timeout: float = 2.0) -> None:
        """Asynchronously drain active streams and deterministically close all retained SDK transports."""
        running_loop = asyncio.get_running_loop()
        shared_task: asyncio.Task[None] | None = None
        is_owner = False

        with self._lock:
            if self._ashutdown_complete:
                return
            if (
                self._ashutdown_task is not None
                and self._ashutdown_loop is running_loop
                and not self._ashutdown_task.done()
            ):
                shared_task = self._ashutdown_task
            else:
                self._shutdown_called = True
                shared_task = running_loop.create_task(
                    self._perform_ashutdown(active_stream_timeout=active_stream_timeout)
                )
                self._ashutdown_task = shared_task
                self._ashutdown_loop = running_loop
                is_owner = True

        if is_owner:
            await shared_task
        else:
            await asyncio.shield(shared_task)

    async def _perform_ashutdown(self, *, active_stream_timeout: float = 2.0) -> None:
        running_loop = asyncio.get_running_loop()
        errors: list[BaseException] = []

        with self._lock:
            prepared_records: list[_RegisteredStreamResource] = []
            active_records: list[_RegisteredStreamResource] = []
            for rec in self._stream_resources.values():
                if rec.state in {"prepared", "cleanup_pending"}:
                    prepared_records.append(rec)
                else:
                    active_records.append(rec)

        failed_prepared_tokens: set[str] = set()
        for rec in prepared_records:
            with self._lock:
                rec.closing_count += 1
            closed = False
            try:
                await close_operation_client_async(rec.llm, suppress_errors=False)
                closed = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failed_prepared_tokens.add(rec.token)
                errors.append(exc)
            finally:
                with self._lock:
                    rec.closing_count = max(0, rec.closing_count - 1)
                if closed:
                    self._unregister_stream_record(rec.token, rec)
                self._release_stream_record_logical_state(
                    rec,
                    mark_cleanup_pending=not closed,
                    running_loop=running_loop,
                )

        # Allow active streams to finish before cancelling/draining them; never close under a running stream.
        if active_records:
            same_loop_tasks = [
                rec.active_task
                for rec in active_records
                if rec.active_task is not None
                and rec.active_loop is running_loop
                and not rec.active_task.done()
            ]
            if same_loop_tasks:
                try:
                    await asyncio.wait(
                        same_loop_tasks,
                        timeout=max(0.0, active_stream_timeout),
                    )
                except asyncio.CancelledError:
                    for rec in active_records:
                        if rec.cancellation_event is not None:
                            rec.cancellation_event.set()
                        if (
                            rec.active_task is not None
                            and rec.active_loop is running_loop
                            and not rec.active_task.done()
                        ):
                            rec.active_task.cancel()
                    await asyncio.gather(*same_loop_tasks, return_exceptions=True)
                    raise
            else:
                deadline = time.monotonic() + max(0.0, active_stream_timeout)
                while time.monotonic() < deadline and any(
                    not rec.done_event.is_set() for rec in active_records
                ):
                    await asyncio.sleep(0.01)

            still_running_tasks: list[asyncio.Task[Any]] = []
            for rec in active_records:
                if not rec.done_event.is_set():
                    if rec.cancellation_event is not None:
                        rec.cancellation_event.set()
                    if (
                        rec.active_task is not None
                        and rec.active_loop is running_loop
                        and not rec.active_task.done()
                    ):
                        rec.active_task.cancel()
                        still_running_tasks.append(rec.active_task)
            if still_running_tasks:
                await asyncio.gather(*still_running_tasks, return_exceptions=True)

            # Wait briefly for any non-task active markers to hit their finally release hooks.
            drain_deadline = time.monotonic() + 1.0
            while time.monotonic() < drain_deadline and any(
                not rec.done_event.is_set() for rec in active_records
            ):
                await asyncio.sleep(0.01)

        with self._lock:
            leftover_records = [
                rec
                for token, rec in self._stream_resources.items()
                if token not in failed_prepared_tokens
            ]
            pending_quotas = self._clear_jobs_locked()

        # Release queued undispatched quota reservations strictly outside self._lock.
        for qctx in pending_quotas:
            try:
                qctx.release_if_pending()
            except Exception:
                pass

        for rec in leftover_records:
            with self._lock:
                rec.closing_count += 1
            closed = False
            try:
                await close_operation_client_async(rec.llm, suppress_errors=False)
                closed = True
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(exc)
            finally:
                with self._lock:
                    rec.closing_count = max(0, rec.closing_count - 1)
                if closed:
                    self._unregister_stream_record(rec.token, rec)
                self._release_stream_record_logical_state(
                    rec,
                    mark_cleanup_pending=not closed,
                    running_loop=running_loop,
                )

        self._shutdown_executors()
        with self._lock:
            if not errors and not self._stream_resources:
                self._ashutdown_complete = True

        if errors:
            first_err = errors[0]
            if isinstance(first_err, ClientLifecycleError):
                raise first_err
            raise ClientLifecycleError(
                f"Failed to cleanly close SDK transports during async shutdown: {first_err}"
            ) from first_err

    def active_job_count(self) -> int:
        """Return total number of tracked jobs in memory."""
        with self._lock:
            return len(self._jobs)

    def session_owner_job_states(self) -> tuple[frozenset[str], frozenset[str]]:
        """Return `(active_owner_ids, all_job_owner_ids)` for safe session eviction priority."""
        with self._lock:
            active_owners: set[str] = set()
            all_owners: set[str] = set()
            for item in self._jobs.values():
                if not isinstance(item.owner_id, str) or not item.owner_id:
                    continue
                all_owners.add(item.owner_id)
                if item.status in {"queued", "processing"}:
                    active_owners.add(item.owner_id)
            return frozenset(active_owners), frozenset(all_owners)

    def create_job(
        self,
        url_or_id: str,
        *,
        owner_id: str | None = None,
        execution_authorization: ExecutionAuthorization | None = None,
        credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None = None,
        quota_subject: QuotaSubject | None = None,
        quota_engine: QuotaAccountingEngine | None = None,
    ) -> VideoJobSnapshot:
        """Validate video input, enforce queue capacity and quota, register job, and start processing."""
        if execution_authorization is not None:
            if not isinstance(execution_authorization, ExecutionAuthorization):
                raise ExecutionOwnershipMismatchError("Execution authorization is invalid.")
            if owner_id is not None and not hmac.compare_digest(
                owner_id, execution_authorization.owner_id
            ):
                raise ExecutionOwnershipMismatchError(
                    "Execution authorization does not match job owner."
                )
            effective_owner_id: str | None = execution_authorization.owner_id
            active_resolver = (
                credential_resolver if credential_resolver is not None else self._credential_resolver
            )
            if not callable(active_resolver):
                raise ExecutionCredentialUnavailableError(
                    "Execution credential resolver is unavailable."
                )
        else:
            effective_owner_id = owner_id
            active_resolver = None

        active_quota_engine = (
            quota_engine if quota_engine is not None else self._quota_engine
        )
        canonical_video_id = extract_video_id(url_or_id)
        now = _utc_now_iso()
        initial_metadata = (
            VideoMetadata(metadata_status="pending")
            if self._metadata_enabled
            else VideoMetadata(metadata_status="unavailable")
        )
        job = _VideoJob(
            job_id=uuid4().hex[:12],
            video_id=canonical_video_id,
            status="queued",
            stage="validating_video",
            stage_label=STAGE_LABELS["validating_video"],
            metadata=initial_metadata,
            owner_id=effective_owner_id,
            created_at=now,
            updated_at=now,
        )

        max_concurrent = self.max_concurrent_ingestions
        max_pending = self.max_pending_ingestions
        max_total_active = max_concurrent + max_pending
        max_per_session = self.max_session_active_ingestions

        with self._lock:
            if self._shutdown_called:
                raise RuntimeError("Server is shutting down and not accepting new jobs.")
            queued_count = sum(1 for item in self._jobs.values() if item.status == "queued")
            processing_count = sum(
                1 for item in self._jobs.values() if item.status == "processing"
            )
            total_active = queued_count + processing_count
            if effective_owner_id is not None:
                session_active = sum(
                    1
                    for item in self._jobs.values()
                    if item.owner_id == effective_owner_id and item.status in {"queued", "processing"}
                )
                if session_active >= max_per_session:
                    raise IngestionCapacityError(
                        "You already have videos processing in this session. Wait for one to finish before submitting another.",
                        retry_after_seconds=10,
                    )
            if queued_count >= max_pending or total_active >= max_total_active:
                raise IngestionCapacityError(
                    "The video processing queue is currently full. Please wait a moment and try again.",
                    retry_after_seconds=15,
                )
            self._evict_oldest_finished_if_needed()
            if len(self._jobs) >= self._max_jobs:
                raise IngestionCapacityError(
                    "In-memory job capacity is temporarily full. Please wait before submitting another video.",
                    retry_after_seconds=15,
                )

        # Reserve ingestion quota strictly outside self._lock (never nest job and quota locks).
        quota_ctx = _reserve_quota_context(
            active_quota_engine,
            quota_subject,
            QuotaOperation.GEMINI_INGEST,
        )
        registered = False
        try:
            with self._lock:
                if self._shutdown_called:
                    raise RuntimeError("Server is shutting down and not accepting new jobs.")
                queued_count = sum(1 for item in self._jobs.values() if item.status == "queued")
                processing_count = sum(
                    1 for item in self._jobs.values() if item.status == "processing"
                )
                total_active = queued_count + processing_count
                if effective_owner_id is not None:
                    session_active = sum(
                        1
                        for item in self._jobs.values()
                        if item.owner_id == effective_owner_id and item.status in {"queued", "processing"}
                    )
                    if session_active >= max_per_session:
                        raise IngestionCapacityError(
                            "You already have videos processing in this session. Wait for one to finish before submitting another.",
                            retry_after_seconds=10,
                        )
                if queued_count >= max_pending or total_active >= max_total_active:
                    raise IngestionCapacityError(
                        "The video processing queue is currently full. Please wait a moment and try again.",
                        retry_after_seconds=15,
                    )
                self._evict_oldest_finished_if_needed()
                if len(self._jobs) >= self._max_jobs:
                    raise IngestionCapacityError(
                        "In-memory job capacity is temporarily full. Please wait before submitting another video.",
                        retry_after_seconds=15,
                    )
                self._jobs[job.job_id] = job
                if execution_authorization is not None and active_resolver is not None:
                    self._job_resolvers[job.job_id] = active_resolver
                if quota_ctx is not None:
                    self._job_quotas[job.job_id] = quota_ctx
                metadata_epoch = job.metadata_epoch
                snapshot = self._snapshot_locked(job)
                registered = True
        except BaseException:
            if quota_ctx is not None and not registered:
                quota_ctx.release_if_pending()
            raise

        try:
            if execution_authorization is not None:
                self._executor.submit(
                    self._run_job,
                    job.job_id,
                    canonical_video_id,
                    execution_authorization,
                )
            else:
                self._executor.submit(self._run_job, job.job_id, canonical_video_id)
        except Exception:
            with self._lock:
                self._jobs.pop(job.job_id, None)
                self._job_resolvers.pop(job.job_id, None)
                popped_quota = self._job_quotas.pop(job.job_id, None)
            if popped_quota is not None:
                popped_quota.release_if_pending()
            raise

        if self._metadata_enabled and self._metadata_executor is not None:
            try:
                self._metadata_executor.submit(
                    self._run_metadata_job,
                    job.job_id,
                    canonical_video_id,
                    job,
                    metadata_epoch,
                )
            except Exception:
                with self._lock:
                    current_job = self._jobs.get(job.job_id)
                    if (
                        current_job is job
                        and current_job.metadata_epoch == metadata_epoch
                        and current_job.status != "failed"
                    ):
                        current_job.metadata = VideoMetadata(metadata_status="unavailable")
                        current_job.updated_at = _utc_now_iso()

        return snapshot

    def _get_owned_job_locked(
        self,
        job_id: str,
        owner_id: str | None = None,
    ) -> _VideoJob:
        job = self._jobs.get(job_id)
        if job is None:
            raise VideoJobNotFoundError(
                f"Video job '{job_id}' was not found. "
                "Active sessions are stored in memory and cleared on server restart."
            )
        if owner_id is not None and (
            not isinstance(job.owner_id, str)
            or not job.owner_id
            or not hmac.compare_digest(job.owner_id, owner_id)
        ):
            raise VideoJobNotFoundError(
                f"Video job '{job_id}' was not found. "
                "Active sessions are stored in memory and cleared on server restart."
            )
        return job

    def ensure_job_owned(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
    ) -> None:
        """Verify job exists and belongs to owner_id before consuming rate/concurrency capacity."""
        with self._lock:
            self._get_owned_job_locked(job_id, owner_id)

    def get_status(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
    ) -> VideoJobSnapshot:
        """Return an immutable snapshot of the job state or raise VideoJobNotFoundError."""
        with self._lock:
            job = self._get_owned_job_locked(job_id, owner_id)
            return self._snapshot_locked(job)

    def get_metadata(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
    ) -> VideoMetadata:
        """Return current best-effort metadata for a tracked job without external requests."""
        with self._lock:
            job = self._get_owned_job_locked(job_id, owner_id)
            if job.status == "failed" or job.metadata is None:
                return VideoMetadata(metadata_status="unavailable")
            return job.metadata

    def get_transcript(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
    ) -> RetainedTranscript:
        """Return retained original transcript data for a completed job without refetching."""
        with self._lock:
            job = self._get_owned_job_locked(job_id, owner_id)
            if job.status == "failed":
                detail = job.error or "Video indexing failed."
                raise VideoJobNotReadyError(
                    f"Transcript is unavailable because video processing failed: {detail}"
                )
            if job.status != "completed" or job.qa_chain is None:
                raise VideoJobNotReadyError(
                    "Video indexing is still in progress. Please wait until processing completes."
                )
            if job.transcript_data is not None:
                return job.transcript_data
            return build_retained_transcript(video_id=job.video_id)

    def reset_chat_history(
        self,
        job_id: str,
        *,
        owner_id: str | None = None,
    ) -> tuple[str, int]:
        """Clear in-memory conversation history and advance epoch for a job."""
        with self._lock:
            job = self._get_owned_job_locked(job_id, owner_id)
            cleared_count = len(job.chat_history)
            job.chat_history.clear()
            job.chat_epoch += 1
            job.active_chat_owner_token = None
            job.updated_at = _utc_now_iso()
            return job.video_id, cleared_count

    def release_chat_turn(
        self,
        job_id: str,
        job_ref: _VideoJob,
        owner_token: str | None,
    ) -> bool:
        """Release active stateful turn ownership without conflating with stream SDK resource ownership."""
        if owner_token is None:
            return False
        released = False
        with self._lock:
            current_job = self._jobs.get(job_id)
            if (
                current_job is job_ref
                and current_job.active_chat_owner_token == owner_token
            ):
                current_job.active_chat_owner_token = None
                released = True
        return released

    def attach_stream_permit(
        self,
        prepared_job: PreparedJobStream | None,
        permit: Any,
    ) -> bool:
        """Associate an HTTP concurrency permit with a registered stream for shutdown release."""
        token = getattr(prepared_job, "stream_cleanup_token", None)
        if not isinstance(token, str) or not token or permit is None:
            return False
        with self._lock:
            rec = self._stream_resources.get(token)
            if rec is None:
                return False
            rec.permit = permit
            return True

    def mark_stream_active(
        self,
        prepared_job: PreparedJobStream | None,
        *,
        cancellation_event: threading.Event | None = None,
        task: asyncio.Task[Any] | None = None,
    ) -> bool:
        """Transition a prepared stream to active execution; return False if shutdown already started."""
        token = getattr(prepared_job, "stream_cleanup_token", None)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._lock:
            if self._shutdown_called:
                return False
            if isinstance(token, str) and token:
                rec = self._stream_resources.get(token)
                if rec is None:
                    return False
                rec.state = "active"
                if cancellation_event is not None:
                    rec.cancellation_event = cancellation_event
                rec.active_task = task
                rec.active_loop = loop
            return True

    def release_stream_resources(
        self,
        prepared_job: PreparedJobStream | None = None,
        *,
        stream_cleanup_token: str | None = None,
        suppress_errors: bool | None = None,
    ) -> bool:
        """Deterministically close and unregister a request-scoped stream resource once closed."""
        token = (
            stream_cleanup_token
            if stream_cleanup_token is not None
            else getattr(prepared_job, "stream_cleanup_token", None)
        )
        if not isinstance(token, str) or not token:
            return False
        masking_active_exception = (
            (sys.exc_info()[1] is not None) if suppress_errors is None else suppress_errors
        )
        try:
            running_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        with self._lock:
            rec = self._stream_resources.get(token)
            cleanup_fn = self._stream_cleanup_hooks.get(token)
            if rec is None and cleanup_fn is None:
                return False
            if rec is not None:
                if rec.closing_count > 0 and masking_active_exception:
                    return False
                if rec.active_loop is not None and running_loop is not rec.active_loop:
                    if masking_active_exception:
                        return False
                    raise ClientLifecycleError(
                        "Cannot synchronously close stream resource owned by an event loop; "
                        "await aclose_pending_streams() or ashutdown() on the owning loop."
                    )
                rec.closing_count += 1

        closed = False
        try:
            if rec is not None:
                close_operation_client_sync(
                    rec.llm,
                    suppress_errors=False,
                )
                closed = True
            elif cleanup_fn is not None:
                cleanup_fn()
                closed = True
        except Exception:
            if not masking_active_exception:
                raise
            return False
        finally:
            if rec is not None:
                with self._lock:
                    rec.closing_count = max(0, rec.closing_count - 1)
                if not closed:
                    self._release_stream_record_logical_state(
                        rec,
                        mark_cleanup_pending=True,
                        running_loop=running_loop,
                    )
                else:
                    rec.done_event.set()
        if closed:
            if rec is not None:
                self._release_stream_record_logical_state(rec)
                return self._unregister_stream_record(token, rec)
            with self._lock:
                if self._stream_cleanup_hooks.get(token) is cleanup_fn:
                    self._stream_cleanup_hooks.pop(token, None)
                    return True
            return False
        return False

    def _prepare_chat_state(
        self,
        job_id: str,
        question: str,
        *,
        acquire_turn_ownership: bool = False,
        owner_id: str | None = None,
    ) -> tuple[_VideoJob, Runnable, str, str, list[ChatTurn], int, str | None]:
        cleaned_question = normalize_question(question)

        with self._lock:
            if self._shutdown_called:
                raise VideoJobNotReadyError(
                    "Server is shutting down and not accepting new chat requests."
                )
            job = self._get_owned_job_locked(job_id, owner_id)
            if job.status == "failed":
                detail = job.error or "Video indexing failed."
                raise VideoJobNotReadyError(
                    f"Cannot answer questions because video processing failed: {detail}"
                )
            if job.status != "completed" or job.qa_chain is None:
                raise VideoJobNotReadyError(
                    "Video indexing is still in progress. Please wait until processing completes."
                )
            owner_token: str | None = None
            if acquire_turn_ownership:
                if job.active_chat_owner_token is not None:
                    raise ChatInProgressError()
                owner_token = uuid4().hex
                job.active_chat_owner_token = owner_token
            return (
                job,
                job.qa_chain,
                job.video_id,
                cleaned_question,
                list(job.chat_history),
                job.chat_epoch,
                owner_token,
            )

    def _prepare_chat_call(
        self,
        job_id: str,
        question: str,
        *,
        owner_id: str | None = None,
    ) -> tuple[Runnable, str, str, list[ChatTurn], int]:
        _, qa_chain, video_id, cleaned_question, history_snapshot, chat_epoch, _ = (
            self._prepare_chat_state(job_id, question, owner_id=owner_id)
        )
        return qa_chain, video_id, cleaned_question, history_snapshot, chat_epoch

    def get_redaction_secrets(self, job_id: str | None = None) -> tuple[str, ...]:
        """Return configured API keys and per-job secrets for safe error redaction."""
        with self._lock:
            secrets: list[str] = list(self._configured_secrets)
            if job_id is not None:
                job = self._jobs.get(job_id)
                if job is not None:
                    for val in job.secret_values:
                        if val and val not in secrets:
                            secrets.append(val)
        for env_secret in extract_secret_values():
            if env_secret and env_secret not in secrets:
                secrets.append(env_secret)
        return tuple(secrets)

    def _register_server_secrets(
        self,
        job_id: str,
        server_secrets: ServerSecretBundle,
    ) -> tuple[str, ...]:
        """Server-configured secrets may use manager-level redaction registration via ServerSecretBundle.

        Visitor-owned credentials must be redacted only through operation-local secret context
        and must never be registered in manager-wide secret collections.
        """
        if not isinstance(server_secrets, ServerSecretBundle):
            raise TypeError(
                "Only ServerSecretBundle instances (never visitor credentials or raw sequences) "
                "may be registered in manager-wide secret collections."
            )
        clean = tuple(dict.fromkeys(val for val in server_secrets.values if val))
        if not clean:
            return ()
        with self._lock:
            self._configured_secrets.update(clean)
            job = self._jobs.get(job_id)
            if job is not None:
                job.secret_values = tuple(dict.fromkeys((*job.secret_values, *clean)))
        return clean

    def commit_chat_turn(
        self,
        job_id: str,
        job_ref: _VideoJob,
        request_epoch: int,
        cleaned_question: str,
        answer_text: str,
        owner_token: str | None = None,
    ) -> bool:
        """Atomically append a completed Q&A turn when job identity, readiness, and epoch match.

        Each ``job_id`` is a capability-scoped in-memory single-session boundary isolated
        from other jobs (even for the same ``video_id``). Advancing ``chat_epoch`` on
        reset, eviction, or shutdown prevents in-flight sync or streaming turns from
        committing stale history.
        """
        if not isinstance(answer_text, str) or not answer_text.strip():
            return False
        with self._lock:
            if self._shutdown_called:
                return False
            current_job = self._jobs.get(job_id)
            if (
                current_job is not job_ref
                or current_job.status != "completed"
                or current_job.chat_epoch != request_epoch
                or (
                    owner_token is not None
                    and current_job.active_chat_owner_token != owner_token
                )
            ):
                return False
            updated_history = normalize_chat_history(
                [
                    *current_job.chat_history,
                    ChatTurn(role="user", content=cleaned_question),
                    ChatTurn(role="assistant", content=answer_text),
                ]
            )
            current_job.chat_history = list(updated_history)
            current_job.updated_at = _utc_now_iso()
            return True

    def ask_question(
        self,
        job_id: str,
        question: str,
        *,
        owner_id: str | None = None,
    ) -> tuple[str, str, str]:
        """Run a question against the indexed RAG chain for a completed job."""
        qa_chain, video_id, cleaned_question, _, _ = self._prepare_chat_call(
            job_id, question, owner_id=owner_id
        )
        secrets = self.get_redaction_secrets(job_id)

        try:
            answer = qa_chain.invoke(cleaned_question)
        except GeminiAPIError:
            raise
        except GEMINI_API_EXCEPTIONS as exc:
            raise to_gemini_api_error(exc, "chat generation", secrets) from exc

        return video_id, cleaned_question, str(answer)

    def ask_question_with_sources(
        self,
        job_id: str,
        question: str,
        *,
        owner_id: str | None = None,
    ) -> tuple[str, str, str, list[RetrievedSource], bool]:
        """Run a single-retrieval grounded question and return answer, sources, and abstention flag."""
        qa_chain, video_id, cleaned_question, _, _ = self._prepare_chat_call(
            job_id, question, owner_id=owner_id
        )
        invoke_with_sources_fn = getattr(qa_chain, "invoke_with_sources", None)
        secrets = self.get_redaction_secrets(job_id)

        try:
            if callable(invoke_with_sources_fn):
                grounded = invoke_with_sources_fn(cleaned_question)
                answer_text, sources, is_abstention = _extract_grounded_response(
                    grounded,
                    video_id,
                )
            else:
                answer_text = str(qa_chain.invoke(cleaned_question))
                sources = []
                is_abstention = detect_answer_abstention(answer_text)
        except GeminiAPIError:
            raise
        except GEMINI_API_EXCEPTIONS as exc:
            raise to_gemini_api_error(exc, "chat generation", secrets) from exc

        return video_id, cleaned_question, answer_text, sources, is_abstention

    def _create_operation_embeddings(
        self,
        settings: Settings | RuntimeSettings,
        *,
        api_key: str | None = None,
    ) -> Any:
        if api_key is not None:
            effective_key = api_key
        elif isinstance(settings, Settings):
            effective_key = settings.gemini_api_key
        else:
            raise ConfigurationError("Gemini API key is missing for embedding generation.")
        return pipeline_module.create_embeddings(
            model=settings.embedding_model,
            api_key=effective_key,
            timeout=settings.request_timeout,
        )

    def _create_operation_llm(
        self,
        settings: Settings | RuntimeSettings,
        *,
        api_key: str | None = None,
    ) -> Runnable:
        if api_key is not None:
            effective_key = api_key
        elif isinstance(settings, Settings):
            effective_key = settings.gemini_api_key
        else:
            raise ConfigurationError("Gemini API key is missing for LLM generation.")
        return pipeline_module.create_llm(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=effective_key,
            timeout=settings.request_timeout,
            max_retries=settings.max_retries,
        )

    def _collect_operation_secrets(
        self,
        base_secrets: Sequence[str],
        *clients: object,
    ) -> tuple[str, ...]:
        """Combine operation-local secrets without mutating manager-wide secret sets."""
        extra: list[str] = []
        for client in clients:
            if client is None:
                continue
            extra.extend(
                extract_secret_values(
                    getattr(client, "google_api_key", None),
                    getattr(client, "api_key", None),
                )
            )
        return tuple(dict.fromkeys((*base_secrets, *extra)))

    def _validate_call_authorization(
        self,
        owner_id: str | None,
        execution_authorization: ExecutionAuthorization | None,
        credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None,
    ) -> tuple[
        str | None,
        Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None,
        bool,
    ]:
        if execution_authorization is None:
            return owner_id, None, False
        if not isinstance(execution_authorization, ExecutionAuthorization):
            raise ExecutionOwnershipMismatchError("Execution authorization is invalid.")
        if owner_id is not None and not hmac.compare_digest(
            owner_id, execution_authorization.owner_id
        ):
            raise ExecutionOwnershipMismatchError(
                "Execution authorization does not match job owner."
            )
        active_resolver = (
            credential_resolver if credential_resolver is not None else self._credential_resolver
        )
        if not callable(active_resolver):
            raise ExecutionCredentialUnavailableError(
                "Execution credential resolver is unavailable."
            )
        return (
            execution_authorization.owner_id,
            active_resolver,
            execution_authorization.credential_source == CREDENTIAL_SOURCE_VISITOR,
        )

    def _load_visitor_runtime_settings(self) -> RuntimeSettings:
        """Load non-Gemini runtime configuration for visitor turns without touching server Gemini config."""
        settings = self._runtime_config_loader()
        if isinstance(settings, RuntimeSettings):
            return settings
        if isinstance(settings, Settings):
            return RuntimeSettings(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                embedding_model=settings.embedding_model,
                retriever_search_type=settings.retriever_search_type,
                retriever_k=settings.retriever_k,
                llm_model=settings.llm_model,
                llm_temperature=settings.llm_temperature,
                transcript_languages=settings.transcript_languages,
                request_timeout=settings.request_timeout,
                max_retries=settings.max_retries,
                summary_max_chars=settings.summary_max_chars,
                summary_sample_window_chars=settings.summary_sample_window_chars,
                supadata_api_key=settings.supadata_api_key,
                max_video_duration_seconds=settings.max_video_duration_seconds,
                max_transcript_chars=settings.max_transcript_chars,
                max_transcript_segments=settings.max_transcript_segments,
                max_transcript_chunks=settings.max_transcript_chunks,
            )
        raise ConfigurationError("Runtime configuration loader returned an invalid settings object.")

    def _revalidate_execution_authorization(
        self,
        execution_authorization: ExecutionAuthorization,
        credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None,
    ) -> ExecutionCredentialSnapshot:
        """Revalidate execution authorization and verify source/version match."""
        if not callable(credential_resolver):
            raise ExecutionCredentialUnavailableError(
                "Execution credential resolver is unavailable."
            )
        snapshot = credential_resolver(execution_authorization)
        if (
            snapshot.credential_source != execution_authorization.credential_source
            or snapshot.key_version != execution_authorization.key_version
        ):
            raise StaleExecutionAuthorizationError(
                "Execution authorization is stale due to credential state change."
            )
        return snapshot

    def ask_conversational_question(
        self,
        job_id: str,
        question: str,
        *,
        history: Sequence[ChatTurn | Mapping[str, Any] | object] | None = None,
        use_session_history: bool = False,
        cancellation_event: threading.Event | None = None,
        owner_id: str | None = None,
        execution_authorization: ExecutionAuthorization | None = None,
        credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None = None,
        quota_subject: QuotaSubject | None = None,
        quota_engine: QuotaAccountingEngine | None = None,
    ) -> tuple[str, str, str, list[RetrievedSource], bool, int]:
        """Run a bounded single-retrieval conversational Q&A turn with optional session memory."""
        explicit_history = normalize_chat_history(history) if history is not None else None
        is_stateful = history is None and use_session_history
        effective_owner_id, active_resolver, is_visitor_auth = self._validate_call_authorization(
            owner_id,
            execution_authorization,
            credential_resolver,
        )
        (
            job,
            qa_chain,
            video_id,
            cleaned_question,
            session_history,
            request_epoch,
            owner_token,
        ) = self._prepare_chat_state(
            job_id,
            question,
            acquire_turn_ownership=is_stateful,
            owner_id=effective_owner_id,
        )
        active_quota_engine = (
            quota_engine if quota_engine is not None else self._quota_engine
        )
        quota_ctx: _OperationQuotaContext | None = None
        turn_embeddings: Any = None
        turn_llm: Any = None
        try:
            if is_stateful and cancellation_event is not None and cancellation_event.is_set():
                raise ChatHistoryInvalidatedError(
                    "Conversation state changed before this turn could be saved."
                )
            quota_ctx = _reserve_quota_context(
                active_quota_engine,
                quota_subject,
                QuotaOperation.GEMINI_QUESTION,
            )
            effective_history = _resolve_effective_history(
                explicit_history,
                session_history,
                use_session_history,
            )
            op_secrets: list[str] = list(self.get_redaction_secrets(job_id))
            current_op = "retrieval"

            requires_deps = getattr(qa_chain, "requires_operation_dependencies", False) is True
            before_emb_dispatch: Callable[[], None] | None = None
            before_llm_dispatch: Callable[[], None] | None = None
            llm_factory: Callable[[], Runnable[Any, Any]] | None = None

            if requires_deps:
                try:
                    if is_visitor_auth:
                        settings: Settings | RuntimeSettings = self._load_visitor_runtime_settings()
                        supadata_key = getattr(settings, "supadata_api_key", None)
                        if isinstance(supadata_key, str) and supadata_key.strip() and supadata_key.strip() not in op_secrets:
                            op_secrets.append(supadata_key.strip())
                    else:
                        settings = self._config_loader()
                        for sec in extract_secret_values(getattr(settings, "gemini_api_key", None)):
                            if sec and sec not in op_secrets:
                                op_secrets.append(sec)
                except ConfigurationError as exc:
                    raise GeminiAPIError(redact_secrets(str(exc), op_secrets)) from exc

                # Operation 1: Query embedding & retrieval (close embeddings before LLM creation).
                emb_api_key: str | None = None
                if execution_authorization is not None:
                    emb_api_key, used_visitor = self._resolve_authorized_api_key(
                        execution_authorization,
                        active_resolver,
                        settings,
                        "retrieval",
                    )
                    if used_visitor and emb_api_key not in op_secrets:
                        op_secrets.append(emb_api_key)
                try:
                    turn_embeddings = self._create_operation_embeddings(settings, api_key=emb_api_key)
                except ConfigurationError as exc:
                    raise GeminiAPIError(redact_secrets(str(exc), op_secrets)) from exc
                except GeminiAPIError as exc:
                    redacted = _redact_gemini_error(
                        exc,
                        op_secrets,
                        is_visitor=is_visitor_auth if execution_authorization is not None else None,
                        operation="retrieval",
                    )
                    if redacted is exc:
                        raise
                    raise redacted from exc.__cause__
                except GEMINI_API_EXCEPTIONS as exc:
                    wrapped = to_gemini_api_error(exc, "retrieval", op_secrets)
                    redacted = _redact_gemini_error(
                        wrapped,
                        op_secrets,
                        is_visitor=is_visitor_auth if execution_authorization is not None else None,
                        operation="retrieval",
                    )
                    raise redacted from exc
                for sec in self._collect_operation_secrets((), turn_embeddings):
                    if sec and sec not in op_secrets:
                        op_secrets.append(sec)

                if execution_authorization is not None:
                    def _revalidate_emb() -> None:
                        if cancellation_event is not None and cancellation_event.is_set():
                            raise ChatHistoryInvalidatedError(
                                "Conversation state changed before this turn could be saved."
                            )
                        self._resolve_authorized_api_key(
                            execution_authorization,
                            active_resolver,
                            settings,
                            "retrieval",
                        )
                        if quota_ctx is not None:
                            quota_ctx.commit_once()

                    def _revalidate_llm() -> None:
                        self._resolve_authorized_api_key(
                            execution_authorization,
                            active_resolver,
                            settings,
                            "chat generation",
                        )

                    before_emb_dispatch = _revalidate_emb
                    before_llm_dispatch = _revalidate_llm
                elif quota_ctx is not None:
                    def _commit_emb_quota() -> None:
                        if cancellation_event is not None and cancellation_event.is_set():
                            raise ChatHistoryInvalidatedError(
                                "Conversation state changed before this turn could be saved."
                            )
                        quota_ctx.commit_once()

                    before_emb_dispatch = _commit_emb_quota

                # Operation 2: Generation client created strictly after query embedding succeeds.
                def _make_turn_llm() -> Runnable[Any, Any]:
                    nonlocal turn_embeddings, turn_llm, current_op
                    if turn_embeddings is not None:
                        emb_to_close = turn_embeddings
                        turn_embeddings = None
                        close_operation_client_sync(emb_to_close)
                    if is_stateful and cancellation_event is not None and cancellation_event.is_set():
                        raise ChatHistoryInvalidatedError(
                            "Conversation state changed before this turn could be saved."
                        )
                    current_op = "chat generation"
                    llm_api_key: str | None = None
                    if execution_authorization is not None:
                        llm_api_key, used_visitor = self._resolve_authorized_api_key(
                            execution_authorization,
                            active_resolver,
                            settings,
                            "chat generation",
                        )
                        if used_visitor and llm_api_key not in op_secrets:
                            op_secrets.append(llm_api_key)
                    try:
                        created_llm = self._create_operation_llm(settings, api_key=llm_api_key)
                    except ConfigurationError as exc:
                        raise GeminiAPIError(redact_secrets(str(exc), op_secrets)) from exc
                    turn_llm = created_llm
                    for sec in self._collect_operation_secrets((), turn_llm):
                        if sec and sec not in op_secrets:
                            op_secrets.append(sec)
                    return created_llm

                llm_factory = _make_turn_llm
            else:
                if is_visitor_auth:
                    raise ExecutionCredentialUnavailableError(
                        "Decoupled Q&A execution is unavailable for visitor credentials."
                    )
                if cancellation_event is not None and cancellation_event.is_set():
                    raise ChatHistoryInvalidatedError(
                        "Conversation state changed before this turn could be saved."
                    )
                if execution_authorization is not None:
                    self._revalidate_execution_authorization(
                        execution_authorization,
                        active_resolver,
                    )
                if quota_ctx is not None:
                    quota_ctx.commit_once()
                current_op = "chat generation"

            try:
                answer_text, sources, is_abstention, history_turns_used = _run_qa_chain_sync(
                    qa_chain,
                    video_id,
                    cleaned_question,
                    effective_history,
                    op_secrets,
                    embeddings=turn_embeddings,
                    llm=turn_llm,
                    llm_factory=llm_factory,
                    before_embedding_dispatch=before_emb_dispatch,
                    before_llm_dispatch=before_llm_dispatch,
                    require_visitor_hooks=is_visitor_auth,
                )
            except GeminiAPIError as exc:
                redacted = _redact_gemini_error(
                    exc,
                    op_secrets,
                    is_visitor=is_visitor_auth if execution_authorization is not None else None,
                    operation=current_op,
                )
                if redacted is exc:
                    raise
                raise redacted from exc.__cause__
            except GEMINI_API_EXCEPTIONS as exc:
                wrapped = to_gemini_api_error(exc, current_op, op_secrets)
                redacted = _redact_gemini_error(
                    wrapped,
                    op_secrets,
                    is_visitor=is_visitor_auth if execution_authorization is not None else None,
                    operation=current_op,
                )
                raise redacted from exc

            if is_stateful:
                if cancellation_event is not None and cancellation_event.is_set():
                    raise ChatHistoryInvalidatedError(
                        "Conversation state changed before this turn could be saved."
                    )
                committed = self.commit_chat_turn(
                    job_id,
                    job,
                    request_epoch,
                    cleaned_question,
                    answer_text,
                    owner_token=owner_token,
                )
                if not committed:
                    raise ChatHistoryInvalidatedError(
                        "Conversation state changed before this turn could be saved."
                    )

            return (
                video_id,
                cleaned_question,
                answer_text,
                sources,
                is_abstention,
                history_turns_used,
            )
        finally:
            if quota_ctx is not None:
                quota_ctx.release_if_pending()
            close_operation_client_sync(turn_llm)
            close_operation_client_sync(turn_embeddings)
            self.release_chat_turn(job_id, job, owner_token)

    def prepare_conversational_stream(
        self,
        job_id: str,
        question: str,
        *,
        history: Sequence[ChatTurn | Mapping[str, Any] | object] | None = None,
        use_session_history: bool = False,
        cancellation_event: threading.Event | None = None,
        prepared_holder: list[PreparedJobStream] | None = None,
        owner_id: str | None = None,
        execution_authorization: ExecutionAuthorization | None = None,
        credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None = None,
        quota_subject: QuotaSubject | None = None,
        quota_engine: QuotaAccountingEngine | None = None,
    ) -> PreparedJobStream:
        """Prepare pre-retrieved prompt state (or single-call fallback) for incremental SSE streaming."""
        explicit_history = normalize_chat_history(history) if history is not None else None
        is_stateful = history is None and use_session_history
        effective_owner_id, active_resolver, is_visitor_auth = self._validate_call_authorization(
            owner_id,
            execution_authorization,
            credential_resolver,
        )
        (
            job,
            qa_chain,
            video_id,
            cleaned_question,
            session_history,
            request_epoch,
            owner_token,
        ) = self._prepare_chat_state(
            job_id,
            question,
            acquire_turn_ownership=is_stateful,
            owner_id=effective_owner_id,
        )
        active_quota_engine = (
            quota_engine if quota_engine is not None else self._quota_engine
        )
        quota_ctx: _OperationQuotaContext | None = None
        turn_embeddings: Any = None
        turn_llm: Any = None
        stream_cleanup_token: str | None = None
        slot_reserved = False
        handoff_completed = False
        try:
            if cancellation_event is not None and cancellation_event.is_set():
                raise ChatHistoryInvalidatedError(
                    "Chat stream cancelled before starting response."
                )
            effective_history = _resolve_effective_history(
                explicit_history,
                session_history,
                use_session_history,
            )
            op_secrets: list[str] = list(self.get_redaction_secrets(job_id))
            should_commit_history = is_stateful
            current_op = "retrieval"

            prepare_stream_fn = getattr(qa_chain, "prepare_chat_stream", None)
            requires_deps = getattr(qa_chain, "requires_operation_dependencies", False) is True
            has_direct_streaming = callable(prepare_stream_fn) and (
                requires_deps
                or (
                    getattr(qa_chain, "retriever", None) is not None
                    and getattr(qa_chain, "llm", None) is not None
                )
            )
            if has_direct_streaming:
                assert callable(prepare_stream_fn)
                supports_conversational = bool(effective_history) and (
                    requires_deps
                    or getattr(qa_chain, "conversational_qa_chain", _UNSET) is not None
                    or getattr(qa_chain, "conversational_qa_prompt", None) is not None
                )
                stream_history = effective_history if supports_conversational else ()
                if requires_deps:
                    # Atomically reserve stream capacity BEFORE reserving quota or constructing a client.
                    with self._lock:
                        if self._shutdown_called:
                            raise VideoJobNotReadyError(
                                "Server is shutting down and not accepting new chat requests."
                            )
                        if (
                            len(self._stream_resources) + self._reserved_stream_slots
                            >= self._max_stream_resources
                        ):
                            raise StreamCapacityError()
                        self._reserved_stream_slots += 1
                        slot_reserved = True
                    quota_ctx = _reserve_quota_context(
                        active_quota_engine,
                        quota_subject,
                        QuotaOperation.GEMINI_QUESTION,
                    )
                    try:
                        if is_visitor_auth:
                            settings: Settings | RuntimeSettings = self._load_visitor_runtime_settings()
                            supadata_key = getattr(settings, "supadata_api_key", None)
                            if isinstance(supadata_key, str) and supadata_key.strip() and supadata_key.strip() not in op_secrets:
                                op_secrets.append(supadata_key.strip())
                        else:
                            settings = self._config_loader()
                            for sec in extract_secret_values(getattr(settings, "gemini_api_key", None)):
                                if sec and sec not in op_secrets:
                                    op_secrets.append(sec)
                    except ConfigurationError as exc:
                        raise GeminiAPIError(redact_secrets(str(exc), op_secrets)) from exc

                    # Operation 1: Query embedding & retrieval (close embeddings before LLM creation).
                    emb_api_key: str | None = None
                    if execution_authorization is not None:
                        emb_api_key, used_visitor = self._resolve_authorized_api_key(
                            execution_authorization,
                            active_resolver,
                            settings,
                            "retrieval",
                        )
                        if used_visitor and emb_api_key not in op_secrets:
                            op_secrets.append(emb_api_key)
                    try:
                        turn_embeddings = self._create_operation_embeddings(settings, api_key=emb_api_key)
                    except ConfigurationError as exc:
                        raise GeminiAPIError(redact_secrets(str(exc), op_secrets)) from exc
                    except GeminiAPIError as exc:
                        redacted = _redact_gemini_error(
                            exc,
                            op_secrets,
                            is_visitor=is_visitor_auth if execution_authorization is not None else None,
                            operation="retrieval",
                        )
                        if redacted is exc:
                            raise
                        raise redacted from exc.__cause__
                    except GEMINI_API_EXCEPTIONS as exc:
                        wrapped = to_gemini_api_error(exc, "retrieval", op_secrets)
                        redacted = _redact_gemini_error(
                            wrapped,
                            op_secrets,
                            is_visitor=is_visitor_auth if execution_authorization is not None else None,
                            operation="retrieval",
                        )
                        raise redacted from exc
                    for sec in self._collect_operation_secrets((), turn_embeddings):
                        if sec and sec not in op_secrets:
                            op_secrets.append(sec)

                    before_emb_dispatch: Callable[[], None] | None = None
                    if execution_authorization is not None:
                        def _revalidate_emb() -> None:
                            if cancellation_event is not None and cancellation_event.is_set():
                                raise ChatHistoryInvalidatedError(
                                    "Chat stream cancelled before starting response."
                                )
                            self._resolve_authorized_api_key(
                                execution_authorization,
                                active_resolver,
                                settings,
                                "retrieval",
                            )
                            if quota_ctx is not None:
                                quota_ctx.commit_once()

                        before_emb_dispatch = _revalidate_emb
                    elif quota_ctx is not None:
                        def _commit_stream_emb_quota() -> None:
                            if cancellation_event is not None and cancellation_event.is_set():
                                raise ChatHistoryInvalidatedError(
                                    "Chat stream cancelled before starting response."
                                )
                            quota_ctx.commit_once()

                        before_emb_dispatch = _commit_stream_emb_quota

                    # Operation 2: Generation client created strictly after query embedding succeeds.
                    def _make_stream_llm() -> Runnable[Any, Any]:
                        nonlocal turn_embeddings, turn_llm, current_op
                        if turn_embeddings is not None:
                            emb_to_close = turn_embeddings
                            turn_embeddings = None
                            close_operation_client_sync(emb_to_close)
                        if cancellation_event is not None and cancellation_event.is_set():
                            raise ChatHistoryInvalidatedError(
                                "Chat stream cancelled before starting response."
                            )
                        current_op = "chat generation"
                        llm_api_key: str | None = None
                        if execution_authorization is not None:
                            llm_api_key, used_visitor = self._resolve_authorized_api_key(
                                execution_authorization,
                                active_resolver,
                                settings,
                                "chat generation",
                            )
                            if used_visitor and llm_api_key not in op_secrets:
                                op_secrets.append(llm_api_key)
                        try:
                            created_llm = self._create_operation_llm(settings, api_key=llm_api_key)
                        except ConfigurationError as exc:
                            raise GeminiAPIError(redact_secrets(str(exc), op_secrets)) from exc
                        turn_llm = created_llm
                        for sec in self._collect_operation_secrets((), turn_llm):
                            if sec and sec not in op_secrets:
                                op_secrets.append(sec)
                        return created_llm

                    prep_kwargs: dict[str, Any] = {
                        "history": stream_history,
                        "embeddings": turn_embeddings,
                        "llm": None,
                        "close_llm_on_stream_end": True,
                    }
                    if _supports_kwarg(prepare_stream_fn, "llm_factory"):
                        prep_kwargs["llm_factory"] = _make_stream_llm
                    elif is_visitor_auth:
                        raise ExecutionCredentialUnavailableError(
                            "Decoupled stream authorization is unavailable for visitor credentials."
                        )
                    else:
                        prep_kwargs["llm"] = _make_stream_llm()
                    if before_emb_dispatch is not None:
                        if _supports_kwarg(prepare_stream_fn, "before_embedding_dispatch"):
                            prep_kwargs["before_embedding_dispatch"] = before_emb_dispatch
                        elif is_visitor_auth:
                            raise ExecutionCredentialUnavailableError(
                                "Decoupled stream authorization is unavailable for visitor credentials."
                            )
                    if _supports_kwarg(prepare_stream_fn, "extra_secrets"):
                        prep_kwargs["extra_secrets"] = tuple(op_secrets)

                    try:
                        prepared = prepare_stream_fn(cleaned_question, **prep_kwargs)
                    except GeminiAPIError as exc:
                        redacted = _redact_gemini_error(
                            exc,
                            op_secrets,
                            is_visitor=is_visitor_auth if execution_authorization is not None else None,
                            operation=current_op,
                        )
                        if redacted is exc:
                            raise
                        raise redacted from exc.__cause__
                    except GEMINI_API_EXCEPTIONS as exc:
                        wrapped = to_gemini_api_error(exc, current_op, op_secrets)
                        redacted = _redact_gemini_error(
                            wrapped,
                            op_secrets,
                            is_visitor=is_visitor_auth if execution_authorization is not None else None,
                            operation=current_op,
                        )
                        raise redacted from exc

                    # Post-creation gate before registering stream resources; except closes turn_llm on stale auth.
                    if execution_authorization is not None:
                        self._revalidate_execution_authorization(
                            execution_authorization,
                            active_resolver,
                        )
                else:
                    if is_visitor_auth:
                        raise ExecutionCredentialUnavailableError(
                            "Decoupled streaming execution is unavailable for visitor credentials."
                        )
                    quota_ctx = _reserve_quota_context(
                        active_quota_engine,
                        quota_subject,
                        QuotaOperation.GEMINI_QUESTION,
                    )
                    if cancellation_event is not None and cancellation_event.is_set():
                        raise ChatHistoryInvalidatedError(
                            "Chat stream cancelled before starting response."
                        )
                    if execution_authorization is not None:
                        self._revalidate_execution_authorization(
                            execution_authorization,
                            active_resolver,
                        )
                    if quota_ctx is not None:
                        quota_ctx.commit_once()
                    try:
                        prepared = prepare_stream_fn(cleaned_question, history=stream_history)
                    except GeminiAPIError as exc:
                        redacted = _redact_gemini_error(
                            exc,
                            op_secrets,
                            is_visitor=is_visitor_auth if execution_authorization is not None else None,
                            operation="retrieval",
                        )
                        if redacted is exc:
                            raise
                        raise redacted from exc.__cause__
                    except GEMINI_API_EXCEPTIONS as exc:
                        wrapped = to_gemini_api_error(exc, "retrieval", op_secrets)
                        redacted = _redact_gemini_error(
                            wrapped,
                            op_secrets,
                            is_visitor=is_visitor_auth if execution_authorization is not None else None,
                            operation="retrieval",
                        )
                        raise redacted from exc

                sanitized_sources = tuple(
                    sanitize_retrieved_source(src, default_video_id=video_id)
                    for src in prepared.sources
                )
                merged_secrets = tuple(dict.fromkeys((*op_secrets, *prepared.secrets)))
                if requires_deps and callable(getattr(prepared.llm, "close", None)):
                    stream_cleanup_token = uuid4().hex
                    # Capture ONLY the stream LLM wrapper, never PreparedChatStream (prompt/sources/secrets).
                    stream_llm = prepared.llm

                    def _close_stream_llm() -> None:
                        close_operation_client_sync(stream_llm, suppress_errors=True)

                    rec = _RegisteredStreamResource(
                        token=stream_cleanup_token,
                        job_id=job_id,
                        job_ref=job,
                        owner_token=owner_token,
                        llm=stream_llm,
                        state="prepared",
                        cancellation_event=cancellation_event,
                    )
                    with self._lock:
                        if self._shutdown_called:
                            raise VideoJobNotReadyError(
                                "Server is shutting down and not accepting new chat requests."
                            )
                        self._stream_resources[stream_cleanup_token] = rec
                        self._stream_cleanup_hooks[stream_cleanup_token] = _close_stream_llm
                        if slot_reserved:
                            self._reserved_stream_slots = max(0, self._reserved_stream_slots - 1)
                            slot_reserved = False
                elif slot_reserved:
                    with self._lock:
                        self._reserved_stream_slots = max(0, self._reserved_stream_slots - 1)
                        slot_reserved = False
                prepared_job = PreparedJobStream(
                    job_id=job_id,
                    job_ref=job,
                    video_id=video_id,
                    cleaned_question=cleaned_question,
                    request_epoch=request_epoch,
                    should_commit_history=should_commit_history,
                    sources=sanitized_sources,
                    history_turns_used=prepared.history_turns_used,
                    secrets=merged_secrets,
                    prepared_stream=prepared,
                    fallback_answer=None,
                    owner_token=owner_token,
                    stream_cleanup_token=stream_cleanup_token,
                )
                if stream_cleanup_token is not None:
                    with self._lock:
                        registered_close = self._stream_cleanup_hooks.get(stream_cleanup_token)
                    if registered_close is not None:
                        weakref.finalize(
                            prepared_job,
                            _finalize_stream_cleanup,
                            weakref.ref(self),
                            stream_cleanup_token,
                            registered_close,
                        )
            else:
                if is_visitor_auth:
                    raise ExecutionCredentialUnavailableError(
                        "Decoupled Q&A execution is unavailable for visitor credentials."
                    )
                quota_ctx = _reserve_quota_context(
                    active_quota_engine,
                    quota_subject,
                    QuotaOperation.GEMINI_QUESTION,
                )
                if cancellation_event is not None and cancellation_event.is_set():
                    raise ChatHistoryInvalidatedError(
                        "Chat stream cancelled before starting response."
                    )
                if execution_authorization is not None:
                    self._revalidate_execution_authorization(
                        execution_authorization,
                        active_resolver,
                    )
                if quota_ctx is not None:
                    quota_ctx.commit_once()
                try:
                    answer_text, sources, _is_abstention, history_turns_used = _run_qa_chain_sync(
                        qa_chain,
                        video_id,
                        cleaned_question,
                        effective_history,
                        op_secrets,
                    )
                except GeminiAPIError as exc:
                    redacted = _redact_gemini_error(
                        exc,
                        op_secrets,
                        is_visitor=is_visitor_auth if execution_authorization is not None else None,
                        operation="chat generation",
                    )
                    if redacted is exc:
                        raise
                    raise redacted from exc.__cause__
                prepared_job = PreparedJobStream(
                    job_id=job_id,
                    job_ref=job,
                    video_id=video_id,
                    cleaned_question=cleaned_question,
                    request_epoch=request_epoch,
                    should_commit_history=should_commit_history,
                    sources=tuple(sources),
                    history_turns_used=history_turns_used,
                    secrets=tuple(op_secrets),
                    prepared_stream=None,
                    fallback_answer=answer_text,
                    owner_token=owner_token,
                    stream_cleanup_token=None,
                )

            if prepared_holder is not None:
                prepared_holder.append(prepared_job)
            if cancellation_event is not None and cancellation_event.is_set():
                raise ChatHistoryInvalidatedError(
                    "Chat stream cancelled before starting response."
                )
            handoff_completed = True
            return prepared_job
        except BaseException:
            if not handoff_completed:
                if stream_cleanup_token is not None:
                    self.release_stream_resources(
                        stream_cleanup_token=stream_cleanup_token,
                        suppress_errors=True,
                    )
                else:
                    close_operation_client_sync(turn_llm)
            self.release_chat_turn(job_id, job, owner_token)
            raise
        finally:
            if quota_ctx is not None:
                quota_ctx.release_if_pending()
            if slot_reserved:
                with self._lock:
                    self._reserved_stream_slots = max(0, self._reserved_stream_slots - 1)
            close_operation_client_sync(turn_embeddings)

    def _resolve_authorized_api_key(
        self,
        execution_authorization: ExecutionAuthorization,
        credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None,
        settings: Settings | RuntimeSettings | None,
        operation_label: str,
    ) -> tuple[str, bool]:
        """Revalidate authorization immediately before a provider stage without retaining snapshots."""
        snapshot = self._revalidate_execution_authorization(
            execution_authorization,
            credential_resolver,
        )
        if snapshot.uses_visitor_credential:
            visitor_key = snapshot.require_visitor_api_key()
            return visitor_key, True
        if not isinstance(settings, Settings):
            raise ConfigurationError(
                f"Server Gemini API key is missing for {operation_label}."
            )
        return settings.gemini_api_key, False

    def _run_summarization(
        self,
        qa_chain: Runnable,
        secrets: list[str],
        *,
        settings: Settings | RuntimeSettings | None = None,
        execution_authorization: ExecutionAuthorization | None = None,
        credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot] | None = None,
    ) -> tuple[str | None, SummaryCoverage | None, SummaryStatus, str | None]:
        """Run single-attempt auto-summarization isolated from FAISS/Q&A readiness."""
        summary_coverage = _sanitize_summary_coverage(
            getattr(qa_chain, "summary_coverage", None)
        )
        summary_llm: Any = None
        active_secrets = list(secrets)
        is_visitor_auth = (
            execution_authorization is not None
            and execution_authorization.credential_source == CREDENTIAL_SOURCE_VISITOR
        )
        result: tuple[str | None, SummaryCoverage | None, SummaryStatus, str | None] | None = None
        primary_failed = False
        cleanup_error: Exception | None = None
        release_error: Exception | None = None
        try:
            summarize_fn = getattr(qa_chain, "summarize", None)
            requires_deps = getattr(qa_chain, "requires_operation_dependencies", False) is True
            if callable(summarize_fn) and requires_deps:
                if settings is None:
                    raise ConfigurationError(
                        "Summary LLM settings are missing for decoupled summarization."
                    )
                summary_api_key: str | None = None
                if execution_authorization is not None:
                    summary_api_key, used_visitor = self._resolve_authorized_api_key(
                        execution_authorization,
                        credential_resolver,
                        settings,
                        "summarization",
                    )
                    if used_visitor and summary_api_key not in active_secrets:
                        active_secrets.append(summary_api_key)
                elif not isinstance(settings, Settings):
                    raise ConfigurationError(
                        "Server Gemini API key is missing for summarization."
                    )
                summary_llm = self._create_operation_llm(settings, api_key=summary_api_key)
                for sec in extract_secret_values(
                    getattr(summary_llm, "google_api_key", None),
                    getattr(summary_llm, "api_key", None),
                ):
                    if sec and sec not in active_secrets:
                        active_secrets.append(sec)
                # Final dispatch-time gate: closes summary_llm in finally if authorization went stale.
                if execution_authorization is not None:
                    self._resolve_authorized_api_key(
                        execution_authorization,
                        credential_resolver,
                        settings,
                        "summarization",
                    )
                summary = summarize_fn(self._summary_prompt, llm=summary_llm)
            elif callable(summarize_fn):
                if is_visitor_auth:
                    raise ExecutionCredentialUnavailableError(
                        "Decoupled summary execution is unavailable for visitor credentials."
                    )
                if execution_authorization is not None:
                    self._resolve_authorized_api_key(
                        execution_authorization,
                        credential_resolver,
                        settings,
                        "summarization",
                    )
                summary = summarize_fn(self._summary_prompt)
            else:
                if is_visitor_auth:
                    raise ExecutionCredentialUnavailableError(
                        "Decoupled summary execution is unavailable for visitor credentials."
                    )
                if execution_authorization is not None:
                    self._resolve_authorized_api_key(
                        execution_authorization,
                        credential_resolver,
                        settings,
                        "summarization",
                    )
                summary = qa_chain.invoke(self._summary_prompt)
            summary_text = str(summary).strip()
            if not summary_text:
                raise EmptyLLMResponseError("Gemini returned an empty summary response.")
            result = (summary_text, summary_coverage, "completed", None)
        except ExecutionAuthorizationError as exc:
            primary_failed = True
            result = (None, None, "failed", _safe_auth_error_message(exc, operation="summarization"))
        except GeminiAuthError as exc:
            primary_failed = True
            result = (
                None,
                None,
                "failed",
                _format_provider_error_for_source(
                    exc,
                    operation="summarization",
                    is_visitor=is_visitor_auth,
                    secrets=active_secrets,
                ),
            )
        except (ConfigurationError, EmptyLLMResponseError, GeminiAPIError, ValueError) as exc:
            primary_failed = True
            detail = redact_secrets(str(exc), active_secrets) or "Summary generation failed."
            result = (None, None, "failed", detail)
        except GEMINI_API_EXCEPTIONS as exc:
            primary_failed = True
            wrapped = to_gemini_api_error(exc, "summarization", active_secrets)
            result = (
                None,
                None,
                "failed",
                _format_provider_error_for_source(
                    wrapped,
                    operation="summarization",
                    is_visitor=is_visitor_auth,
                    secrets=active_secrets,
                ),
            )
        except Exception as exc:  # pragma: no cover - defensive summary isolation boundary
            primary_failed = True
            sanitized = redact_secrets(str(exc), active_secrets)
            detail = (
                f"Summary generation failed ({exc.__class__.__name__}): {sanitized}"
                if sanitized
                else f"Summary generation failed ({exc.__class__.__name__})."
            )
            result = (None, None, "failed", detail)
        finally:
            try:
                if summary_llm is not None:
                    # Single bounded retry allows transient close failures to complete without re-dispatching.
                    for _attempt in range(2):
                        try:
                            close_operation_client_sync(summary_llm, suppress_errors=False)
                            cleanup_error = None
                            break
                        except Exception as exc:
                            cleanup_error = exc
            finally:
                try:
                    _release_pipeline_summary_resources(qa_chain)
                except Exception as exc:
                    release_error = exc

        if cleanup_error is not None:
            sanitized_cleanup = redact_secrets(str(cleanup_error), active_secrets)
            _logger.warning(
                "Summary client cleanup failed (%s)%s.",
                cleanup_error.__class__.__name__,
                f": {sanitized_cleanup}" if sanitized_cleanup else "",
            )
        if release_error is not None:
            sanitized_release = redact_secrets(str(release_error), active_secrets)
            _logger.warning(
                "Summary resource release failed (%s)%s.",
                release_error.__class__.__name__,
                f": {sanitized_release}" if sanitized_release else "",
            )

        if not primary_failed and (cleanup_error is not None or release_error is not None):
            if cleanup_error is not None:
                return (
                    None,
                    None,
                    "failed",
                    "Summary client cleanup failed; summary was marked failed.",
                )
            return (
                None,
                None,
                "failed",
                "Summary resource cleanup failed; summary was marked failed.",
            )
        assert result is not None
        return result

    def _run_metadata_job(
        self,
        job_id: str,
        video_id: str,
        job_ref: _VideoJob,
        metadata_epoch: int,
    ) -> None:
        with self._lock:
            if (
                self._shutdown_called
                or self._jobs.get(job_id) is not job_ref
                or job_ref.status == "failed"
                or job_ref.metadata_epoch != metadata_epoch
            ):
                return

        try:
            fetched = self._metadata_fetcher(video_id)
        except Exception:  # pragma: no cover - defensive metadata isolation boundary
            fetched = VideoMetadata(metadata_status="unavailable")

        if not isinstance(fetched, VideoMetadata):
            fetched = VideoMetadata(metadata_status="unavailable")

        with self._lock:
            current_job = self._jobs.get(job_id)
            if (
                self._shutdown_called
                or current_job is not job_ref
                or current_job.status == "failed"
                or current_job.metadata_epoch != metadata_epoch
            ):
                return
            current_job.metadata = fetched
            current_job.updated_at = _utc_now_iso()

    def _run_job(
        self,
        job_id: str,
        video_id: str,
        execution_authorization: ExecutionAuthorization | None = None,
    ) -> None:
        with self._lock:
            if self._shutdown_called or job_id not in self._jobs:
                self._job_resolvers.pop(job_id, None)
                early_quota = self._job_quotas.pop(job_id, None)
                aborted_early = True
            else:
                early_quota = None
                aborted_early = False
        if aborted_early:
            if early_quota is not None:
                early_quota.release_if_pending()
            return

        self._concurrency_semaphore.acquire()
        job_quota: _OperationQuotaContext | None = None
        try:
            with self._lock:
                job_resolver = self._job_resolvers.pop(job_id, None) or self._credential_resolver
                job_quota = self._job_quotas.pop(job_id, None)
                if self._shutdown_called or job_id not in self._jobs:
                    return

            is_visitor_auth = (
                execution_authorization is not None
                and execution_authorization.credential_source == CREDENTIAL_SOURCE_VISITOR
            )
            server_secrets: list[str] = extract_secret_values()
            operation_secrets: list[str] = list(server_secrets)
            settings: Settings | RuntimeSettings | None = None
            qa_chain: Runnable | None = None
            try:
                self._set_stage(job_id, "validating_video")
                if is_visitor_auth:
                    # Visitor ingestion requires only non-Gemini runtime config + server Supadata key.
                    settings = self._runtime_config_loader()
                    if isinstance(settings, RuntimeSettings):
                        supadata_secrets = list(
                            self._register_server_secrets(
                                job_id,
                                ServerSecretBundle.from_runtime_settings(settings),
                            )
                        )
                        for sec in supadata_secrets:
                            if sec not in server_secrets:
                                server_secrets.append(sec)
                            if sec not in operation_secrets:
                                operation_secrets.append(sec)
                    elif isinstance(settings, Settings):
                        settings = RuntimeSettings(
                            chunk_size=settings.chunk_size,
                            chunk_overlap=settings.chunk_overlap,
                            embedding_model=settings.embedding_model,
                            retriever_search_type=settings.retriever_search_type,
                            retriever_k=settings.retriever_k,
                            llm_model=settings.llm_model,
                            llm_temperature=settings.llm_temperature,
                            transcript_languages=settings.transcript_languages,
                            request_timeout=settings.request_timeout,
                            max_retries=settings.max_retries,
                            summary_max_chars=settings.summary_max_chars,
                            summary_sample_window_chars=settings.summary_sample_window_chars,
                            supadata_api_key=settings.supadata_api_key,
                            max_video_duration_seconds=settings.max_video_duration_seconds,
                            max_transcript_chars=settings.max_transcript_chars,
                            max_transcript_segments=settings.max_transcript_segments,
                            max_transcript_chunks=settings.max_transcript_chunks,
                        )
                        supadata_secrets = list(
                            self._register_server_secrets(
                                job_id,
                                ServerSecretBundle.from_runtime_settings(settings),
                            )
                        )
                        for sec in supadata_secrets:
                            if sec not in server_secrets:
                                server_secrets.append(sec)
                            if sec not in operation_secrets:
                                operation_secrets.append(sec)
                else:
                    settings = self._config_loader()
                    if isinstance(settings, Settings):
                        registered = list(
                            self._register_server_secrets(
                                job_id,
                                ServerSecretBundle.from_settings(settings),
                            )
                        )
                        server_secrets = registered
                        operation_secrets = list(registered)
                    else:
                        extracted = extract_secret_values(
                            getattr(settings, "gemini_api_key", None),
                            getattr(settings, "supadata_api_key", None),
                        )
                        server_secrets = extracted
                        operation_secrets = list(extracted)

                builder_kwargs: dict[str, Any] = {
                    "video_id": video_id,
                    "settings": settings,
                    "on_stage": lambda stage: self._set_stage(job_id, stage),
                }
                if (
                    job_quota is not None
                    and job_quota.subject is not None
                    and _supports_kwarg(self._pipeline_builder, "supadata_quota_gate")
                ):
                    def _pre_supadata_dispatch_check() -> None:
                        with self._lock:
                            if self._shutdown_called or job_id not in self._jobs:
                                raise VideoJobNotReadyError(
                                    "Video processing cancelled because server is shutting down."
                                )
                        if execution_authorization is not None:
                            self._resolve_authorized_api_key(
                                execution_authorization,
                                job_resolver,
                                settings,
                                "transcript fallback",
                            )
                        # Scenario I: do not spend scarce Supadata quota if Gemini reservation expired/invalidated.
                        job_quota.ensure_still_active()

                    builder_kwargs["supadata_quota_gate"] = _SupadataQuotaGate(
                        job_quota.engine,
                        job_quota.subject,
                        _pre_supadata_dispatch_check,
                    )
                if execution_authorization is not None:
                    def _resolve_embedding_credentials() -> tuple[str, tuple[str, ...]]:
                        api_key, used_visitor = self._resolve_authorized_api_key(
                            execution_authorization,
                            job_resolver,
                            settings,
                            "embedding generation",
                        )
                        if used_visitor and api_key not in operation_secrets:
                            operation_secrets.append(api_key)
                        return api_key, tuple(operation_secrets)

                    def _revalidate_before_embedding_dispatch() -> None:
                        with self._lock:
                            if self._shutdown_called or job_id not in self._jobs:
                                raise VideoJobNotReadyError(
                                    "Video processing cancelled because server is shutting down."
                                )
                        self._resolve_authorized_api_key(
                            execution_authorization,
                            job_resolver,
                            settings,
                            "embedding generation",
                        )
                        if job_quota is not None:
                            job_quota.commit_once()

                    supports_cred_resolver = _supports_kwarg(
                        self._pipeline_builder, "embedding_credentials_resolver"
                    )
                    supports_dispatch_gate = _supports_kwarg(
                        self._pipeline_builder, "before_embedding_dispatch"
                    )
                    if is_visitor_auth and (not supports_cred_resolver or not supports_dispatch_gate):
                        raise ExecutionCredentialUnavailableError(
                            "Decoupled embedding authorization is unavailable for visitor credentials."
                        )
                    if supports_cred_resolver:
                        builder_kwargs["embedding_credentials_resolver"] = _resolve_embedding_credentials
                    if supports_dispatch_gate:
                        builder_kwargs["before_embedding_dispatch"] = _revalidate_before_embedding_dispatch
                    elif job_quota is not None:
                        # Legacy server-only pipeline builder without dispatch hook: gate before invocation.
                        _revalidate_before_embedding_dispatch()
                elif job_quota is not None:
                    if _supports_kwarg(self._pipeline_builder, "before_embedding_dispatch"):
                        def _commit_ingest_quota() -> None:
                            with self._lock:
                                if self._shutdown_called or job_id not in self._jobs:
                                    raise VideoJobNotReadyError(
                                        "Video processing cancelled because server is shutting down."
                                    )
                            job_quota.commit_once()

                        builder_kwargs["before_embedding_dispatch"] = _commit_ingest_quota
                    else:
                        with self._lock:
                            if self._shutdown_called or job_id not in self._jobs:
                                raise VideoJobNotReadyError(
                                    "Video processing cancelled because server is shutting down."
                                )
                        job_quota.commit_once()

                qa_chain = self._pipeline_builder(**builder_kwargs)
            except QuotaAdmissionError as exc:
                self._mark_failed(job_id, exc.args[0] if exc.args else "Quota unavailable.", error_code=exc.code)
                return
            except VideoJobNotReadyError as exc:
                self._mark_failed(job_id, str(exc) or "Video processing cancelled.")
                return
            except ExecutionAuthorizationError as exc:
                self._mark_failed(job_id, _safe_auth_error_message(exc, operation="video processing"))
                return
            except GeminiAuthError as exc:
                self._mark_failed(
                    job_id,
                    _format_provider_error_for_source(
                        exc,
                        operation="embedding generation",
                        is_visitor=is_visitor_auth,
                        secrets=operation_secrets,
                    ),
                )
                return
            except (ConfigurationError, TranscriptUnavailableError, GeminiAPIError, ValueError) as exc:
                self._mark_failed(job_id, redact_secrets(str(exc), operation_secrets))
                return
            except GEMINI_API_EXCEPTIONS as exc:
                wrapped = to_gemini_api_error(exc, "processing", operation_secrets)
                self._mark_failed(
                    job_id,
                    _format_provider_error_for_source(
                        wrapped,
                        operation="processing",
                        is_visitor=is_visitor_auth,
                        secrets=operation_secrets,
                    ),
                )
                return
            except Exception as exc:  # pragma: no cover - defensive worker boundary
                sanitized = redact_secrets(str(exc), operation_secrets)
                detail = (
                    f"Unexpected error during processing ({exc.__class__.__name__}): {sanitized}"
                    if sanitized
                    else f"Unexpected error during processing ({exc.__class__.__name__})."
                )
                self._mark_failed(job_id, detail)
                return

            with self._lock:
                aborted = self._shutdown_called or (job_id not in self._jobs)
            if aborted:
                _release_pipeline_summary_resources(qa_chain)
                qa_chain = None
                self._mark_failed(job_id, "Video processing cancelled because server is shutting down.")
                return

            self._set_stage(job_id, "preparing_assistant")
            retained_transcript = _extract_pipeline_transcript(qa_chain, video_id)
            summary_text, summary_coverage, summary_status, summary_error = (
                self._run_summarization(
                    qa_chain,
                    server_secrets,
                    settings=settings,
                    execution_authorization=execution_authorization,
                    credential_resolver=job_resolver,
                )
            )

            with self._lock:
                job = self._jobs.get(job_id)
                if job is None:
                    return
                if self._shutdown_called:
                    _clear_job_resources(job)
                    job.summary_status = "failed"
                    job.summary_error = None
                    job.status = "failed"
                    job.stage_label = STAGE_LABELS["failed"]
                    job.error = "Video processing cancelled because server is shutting down."
                    job.updated_at = _utc_now_iso()
                    return
                job.qa_chain = qa_chain
                job.transcript_data = retained_transcript
                job.summary = summary_text
                job.summary_coverage = summary_coverage
                job.summary_status = summary_status
                job.summary_error = summary_error
                job.status = "completed"
                job.stage = "completed"
                job.stage_label = STAGE_LABELS["completed"]
                job.completed_stages = list(STAGE_ORDER)
                job.error = None
                job.updated_at = _utc_now_iso()
        finally:
            if job_quota is not None:
                job_quota.release_if_pending()
            with self._lock:
                self._job_resolvers.pop(job_id, None)
                self._job_quotas.pop(job_id, None)
            self._concurrency_semaphore.release()

    def _set_stage(self, job_id: str, stage: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status in {"completed", "failed"}:
                return
            job.status = "processing"
            job.stage = stage
            job.stage_label = STAGE_LABELS.get(stage, stage.replace("_", " ").capitalize())
            if stage in STAGE_ORDER:
                idx = STAGE_ORDER.index(stage)
                job.completed_stages = list(STAGE_ORDER[:idx])
            job.updated_at = _utc_now_iso()

    def _mark_failed(
        self,
        job_id: str,
        error_message: str,
        *,
        error_code: str | None = None,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            _clear_job_resources(job)
            job.summary_status = "failed"
            job.summary_error = None
            job.status = "failed"
            job.stage_label = STAGE_LABELS["failed"]
            job.error = error_message or "Video processing failed."
            job.error_code = error_code
            job.updated_at = _utc_now_iso()

    def _evict_oldest_finished_if_needed(self) -> None:
        if len(self._jobs) < self._max_jobs:
            return
        for existing_id, existing_job in list(self._jobs.items()):
            if existing_job.status in {"completed", "failed"}:
                _clear_job_resources(existing_job)
                del self._jobs[existing_id]
                if len(self._jobs) < self._max_jobs:
                    return

    @staticmethod
    def _snapshot_locked(job: _VideoJob) -> VideoJobSnapshot:
        return VideoJobSnapshot(
            job_id=job.job_id,
            video_id=job.video_id,
            status=job.status,
            stage=job.stage,
            stage_label=job.stage_label,
            completed_stages=list(job.completed_stages),
            summary=job.summary,
            summary_coverage=job.summary_coverage,
            summary_status=job.summary_status,
            summary_error=job.summary_error,
            metadata=job.metadata,
            error=job.error,
            error_code=job.error_code,
            created_at=job.created_at,
            updated_at=job.updated_at,
        )

