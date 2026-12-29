"""FastAPI HTTP route handlers for ClipSense."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
import hmac
import inspect
import json
import threading
from typing import Any, TypeVar
import weakref

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.types import Receive, Scope, Send

from services.clipsense.config import EMBEDDING_MODEL, LLM_MODEL
from services.clipsense.metadata import MetadataAvailabilityStatus
from services.clipsense.errors import (
    GEMINI_API_EXCEPTIONS,
    EmptyLLMResponseError,
    GeminiAPIError,
    GeminiAuthError,
    GeminiAvailabilityError,
    GeminiQuotaError,
    _is_deadline_exceeded_error,
    extract_secret_values,
    redact_secrets,
    to_gemini_api_error,
)
from services.clipsense.qa_chain import (
    ProviderCompletionError,
    StreamCompletionTracker,
    close_operation_client_async,
    close_operation_client_sync,
    requires_strict_provider_completion,
)
from services.clipsense.timestamp_grounding import RetrievedSource, detect_answer_abstention

from backend.auth import (
    AUTH_MODE_PASSPHRASE,
    AUTH_MODE_PUBLIC_DEMO,
    AuthenticatedSession,
    ByokAccessForbiddenError,
    ByokCredentialStatus,
    ByokCredentialValidationError,
    InMemorySessionStore,
    SESSION_COOKIE_NAME,
    UnauthenticatedError,
    clear_session_cookie,
    set_session_cookie,
    verify_same_origin,
)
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
from backend.jobs import (
    ChatHistoryInvalidatedError,
    ChatInProgressError,
    QuotaAdmissionError,
    VideoJobManager,
    VideoJobNotFoundError,
    VideoJobNotReadyError,
    resolve_effective_quota_blocking,
)
from backend.quota import (
    QuotaAccountingEngine,
    QuotaInspection,
    QuotaOperation,
    QuotaSubject,
    QuotaValidationError,
    UNKNOWN_CLIENT_IP,
    canonicalize_client_ip,
)
from backend.rate_limit import (
    AbuseProtectionCoordinator,
    ChatConcurrencyPermit,
    resolve_client_ip,
)
from backend.schemas import (
    AuthLoginRequest,
    AuthLogoutResponse,
    AuthSessionResponse,
    ByokCredentialRequest,
    ByokCredentialStatusResponse,
    ChatRequest,
    ChatResetResponse,
    ChatResponse,
    HealthResponse,
    HistoryStatus,
    ProcessVideoRequest,
    ProcessVideoResponse,
    QuotaDimensionResponse,
    QuotaInfoResponse,
    QuotaOperationAllowanceResponse,
    RetrievedSourceResponse,
    SummaryCoverageResponse,
    TranscriptResponse,
    TranscriptSegmentResponse,
    VideoMetadataResponse,
    VideoStatusResponse,
)

router = APIRouter(prefix="/api", tags=["clipsense"])

_SENSITIVE_VALIDATION_ATTR = "_clipsense_sensitive_validation"
_RouteEndpointT = TypeVar("_RouteEndpointT", bound=Callable[..., Any])


def sensitive_validation(fn: _RouteEndpointT) -> _RouteEndpointT:
    """Mark an endpoint so request validation errors return a fixed non-echoing 422 response."""
    setattr(fn, _SENSITIVE_VALIDATION_ATTR, True)
    return fn


def is_sensitive_validation_request(request: Request) -> bool:
    """Return True when the matched route requires non-echoing validation error responses."""
    route = request.scope.get("route")
    endpoint = getattr(route, "endpoint", None)
    return bool(getattr(endpoint, _SENSITIVE_VALIDATION_ATTR, False))


def get_job_manager(request: Request) -> VideoJobManager:
    """Resolve the application-scoped VideoJobManager from FastAPI state."""
    return request.app.state.job_manager


def get_session_store(request: Request) -> InMemorySessionStore:
    """Resolve the application-scoped InMemorySessionStore from FastAPI state."""
    return request.app.state.session_store


def get_abuse_protection(request: Request) -> AbuseProtectionCoordinator | None:
    """Resolve the optional application-scoped AbuseProtectionCoordinator safely."""
    scope = getattr(request, "scope", None)
    if isinstance(scope, Mapping) and "app" not in scope:
        return None
    try:
        app = request.app
    except (KeyError, AttributeError):
        return None
    state = getattr(app, "state", None)
    return getattr(state, "abuse_protection", None)


def get_quota_engine(request: Request) -> QuotaAccountingEngine:
    """Resolve the mandatory application-scoped QuotaAccountingEngine or fail closed."""
    scope = getattr(request, "scope", None)
    if isinstance(scope, Mapping) and "app" not in scope:
        raise QuotaAdmissionError(
            "Usage quota accounting is currently unavailable. Please try again shortly.",
            status_code=503,
            code="quota_unavailable",
        )
    try:
        app = request.app
    except (KeyError, AttributeError) as exc:
        raise QuotaAdmissionError(
            "Usage quota accounting is currently unavailable. Please try again shortly.",
            status_code=503,
            code="quota_unavailable",
        ) from exc
    state = getattr(app, "state", None)
    engine = getattr(state, "quota_engine", None)
    if not isinstance(engine, QuotaAccountingEngine):
        raise QuotaAdmissionError(
            "Usage quota accounting is currently unavailable. Please try again shortly.",
            status_code=503,
            code="quota_unavailable",
        )
    return engine


def _resolve_quota_client_ip(request: Request) -> str:
    """Resolve canonical IP from trusted proxy logic, mapping non-IP peers (e.g. TestClient) to 'unknown'."""
    raw_ip = resolve_client_ip(request)
    try:
        return canonicalize_client_ip(raw_ip)
    except QuotaValidationError:
        return UNKNOWN_CLIENT_IP


def _quota_error_response(exc: QuotaAdmissionError) -> JSONResponse:
    headers: dict[str, str] = {"Cache-Control": "no-store"}
    if exc.retry_after_seconds is not None:
        headers["Retry-After"] = str(exc.retry_after_seconds)
    return JSONResponse(
        status_code=exc.status_code,
        headers=headers,
        content={"detail": str(exc), "code": exc.code},
    )


def _ensure_job_owned_for_request(
    job_manager: Any,
    job_id: str,
    owner_id: str,
) -> None:
    """Verify job ownership before consuming rate limits or chat concurrency capacity."""
    ensure_fn = getattr(job_manager, "ensure_job_owned", None)
    if callable(ensure_fn):
        ensure_fn(job_id, owner_id=owner_id)
        return
    status_fn = getattr(job_manager, "get_status", None)
    if callable(status_fn):
        if _supports_kwarg(status_fn, "owner_id"):
            status_fn(job_id, owner_id=owner_id)
        else:
            status_fn(job_id)


def require_authenticated_session(
    request: Request,
    session_store: InMemorySessionStore = Depends(get_session_store),
) -> AuthenticatedSession:
    """Enforce valid server-side session cookie before any protected job or AI route."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    session = session_store.get_session(token)
    if session is None:
        raise UnauthenticatedError("Authentication required.")
    return session


def _manager_secrets(job_manager: Any, job_id: str | None = None) -> tuple[str, ...]:
    getter = getattr(job_manager, "get_redaction_secrets", None)
    if callable(getter):
        return tuple(getter(job_id))
    return ()


def _safe_text(text: str | None, extra_secrets: Sequence[str] = ()) -> str | None:
    if text is None:
        return None
    return redact_secrets(text, extract_secret_values(*extra_secrets))


def _safe_detail(exc: BaseException, extra_secrets: Sequence[str] = ()) -> str:
    return redact_secrets(str(exc), extract_secret_values(*extra_secrets))


def _is_gateway_timeout(message: str, exc: BaseException | None = None) -> bool:
    if exc is not None:
        return _is_deadline_exceeded_error(exc, message)
    return _is_deadline_exceeded_error(GeminiAPIError(message), message)


def _gemini_error_status_and_code(
    exc: GeminiAPIError,
    detail: str,
    *,
    is_visitor: bool = False,
) -> tuple[int, str]:
    """Map classified GeminiAPIError subclasses to safe HTTP statuses and API codes without HTTP 401."""
    if isinstance(exc, GeminiAuthError):
        if is_visitor:
            return status.HTTP_400_BAD_REQUEST, "byok_key_rejected"
        return status.HTTP_502_BAD_GATEWAY, "gemini_error"
    if isinstance(exc, GeminiQuotaError):
        return status.HTTP_429_TOO_MANY_REQUESTS, "provider_quota_exceeded"
    if isinstance(exc, GeminiAvailabilityError):
        if _is_gateway_timeout(detail, exc):
            return status.HTTP_504_GATEWAY_TIMEOUT, "gemini_timeout"
        return status.HTTP_502_BAD_GATEWAY, "provider_unavailable"
    is_timeout = _is_gateway_timeout(detail, exc)
    http_status = (
        status.HTTP_504_GATEWAY_TIMEOUT
        if is_timeout
        else status.HTTP_502_BAD_GATEWAY
    )
    code = "gemini_timeout" if is_timeout else "gemini_error"
    return http_status, code


_CHAT_HTTP_ERRORS = (
    ValueError,
    VideoJobNotFoundError,
    ChatInProgressError,
    ChatHistoryInvalidatedError,
    VideoJobNotReadyError,
    QuotaAdmissionError,
    ExecutionAuthorizationError,
    ProviderCompletionError,
    EmptyLLMResponseError,
    GeminiAPIError,
)


def _capture_request_authorization(
    request: Request,
    session: AuthenticatedSession,
    session_store: InMemorySessionStore,
) -> ExecutionAuthorization:
    """Capture fresh non-secret execution authorization bound to the authenticated session cookie."""
    if not isinstance(session, AuthenticatedSession):
        raise UnauthenticatedError("Authentication required.")
    capture_fn = getattr(session_store, "capture_execution_authorization", None)
    resolve_fn = getattr(session_store, "resolve_execution_credentials", None)
    if not callable(capture_fn) or not callable(resolve_fn):
        raise UnauthenticatedError("Authentication required.")
    token = request.cookies.get(SESSION_COOKIE_NAME)
    try:
        authorization = capture_fn(token)
    except (
        ExecutionSessionUnavailableError,
        ExecutionAuthModeIncompatibleError,
        ExecutionCredentialUnavailableError,
    ) as exc:
        raise UnauthenticatedError("Authentication required.") from exc
    if (
        not hmac.compare_digest(authorization.owner_id, session.owner_id)
        or authorization.auth_kind != session.auth_kind
    ):
        raise UnauthenticatedError("Authentication required.")
    return authorization


def _revalidate_authorization(
    authorization: ExecutionAuthorization,
    credential_resolver: Callable[[ExecutionAuthorization], ExecutionCredentialSnapshot],
) -> None:
    """Revalidate authorization immediately before dispatch without reading or retaining raw keys."""
    snapshot = credential_resolver(authorization)
    if (
        snapshot.credential_source != authorization.credential_source
        or snapshot.key_version != authorization.key_version
    ):
        raise StaleExecutionAuthorizationError(
            "Execution authorization is stale due to credential state change."
        )


def _execution_auth_error_status_code_and_detail(
    exc: ExecutionAuthorizationError,
) -> tuple[int, str, str]:
    """Map ExecutionAuthorizationError subclasses to sanitized HTTP status, code, and message."""
    if isinstance(exc, StaleExecutionAuthorizationError):
        return (
            status.HTTP_409_CONFLICT,
            "execution_authorization_stale",
            "Credential state changed before this request could finish. Please retry.",
        )
    if isinstance(exc, ExecutionSessionUnavailableError):
        return (
            status.HTTP_401_UNAUTHORIZED,
            "unauthenticated",
            "Your session expired or became unavailable. Please start a new session and retry.",
        )
    if isinstance(exc, ExecutionAuthModeIncompatibleError):
        return (
            status.HTTP_401_UNAUTHORIZED,
            "unauthenticated",
            "Authentication required.",
        )
    if isinstance(exc, (ExecutionCredentialUnavailableError, ExecutionOwnershipMismatchError)):
        return (
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "execution_authorization_unavailable",
            "Execution authorization is currently unavailable. Please retry.",
        )
    return (
        status.HTTP_409_CONFLICT,
        "execution_authorization_stale",
        "Credential state changed before this request could finish. Please retry.",
    )


def _safe_gemini_detail(
    exc: GeminiAPIError,
    extra_secrets: Sequence[str],
    *,
    is_visitor: bool,
    operation: str = "chat generation",
) -> str:
    if isinstance(exc, GeminiAuthError) and not is_visitor:
        existing = _safe_detail(exc, extra_secrets)
        if (
            existing.startswith("The server's Google Gemini credential was rejected during ")
            and "your api key" not in existing.lower()
        ):
            return existing
        return (
            f"The server's Google Gemini credential was rejected during {operation}. "
            "Please try again later."
        )
    return _safe_detail(exc, extra_secrets)


def _supports_kwarg(fn: Callable[..., object], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


def _chat_http_error_response(
    exc: BaseException,
    extra_secrets: Sequence[str],
    *,
    is_visitor: bool = False,
) -> JSONResponse:
    detail = _safe_detail(exc, extra_secrets)
    if isinstance(exc, ValueError):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": detail, "code": "invalid_request"},
        )
    if isinstance(exc, VideoJobNotFoundError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": detail, "code": "job_not_found"},
        )
    if isinstance(exc, ChatInProgressError):
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": detail, "code": "chat_in_progress"},
        )
    if isinstance(exc, ChatHistoryInvalidatedError):
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": detail, "code": "history_invalidated"},
        )
    if isinstance(exc, VideoJobNotReadyError):
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"detail": detail, "code": "job_not_ready"},
        )
    if isinstance(exc, QuotaAdmissionError):
        return _quota_error_response(exc)
    if isinstance(exc, ExecutionAuthorizationError):
        http_status, code, safe_msg = _execution_auth_error_status_code_and_detail(exc)
        return JSONResponse(
            status_code=http_status,
            headers={"Cache-Control": "no-store"},
            content={"detail": safe_msg, "code": code},
        )
    if isinstance(exc, ProviderCompletionError):
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"detail": detail, "code": exc.code},
        )
    if isinstance(exc, EmptyLLMResponseError):
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"detail": detail, "code": "empty_response"},
        )
    if isinstance(exc, GeminiAPIError):
        detail = _safe_gemini_detail(
            exc,
            extra_secrets,
            is_visitor=is_visitor,
            operation="chat generation",
        )
        http_status, code = _gemini_error_status_and_code(
            exc,
            detail,
            is_visitor=is_visitor,
        )
        headers = (
            {"Cache-Control": "no-store"}
            if isinstance(exc, (GeminiQuotaError, GeminiAuthError))
            else None
        )
        return JSONResponse(
            status_code=http_status,
            headers=headers,
            content={"detail": detail, "code": code},
        )
    raise exc


def _format_sse_event(event_type: str, data: Mapping[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_type}\ndata: {payload}\n\n"


async def _close_stream_iter(stream_iter: Any) -> None:
    if stream_iter is None:
        return
    aclose_fn = getattr(stream_iter, "aclose", None)
    if callable(aclose_fn):
        try:
            await aclose_fn()
        except Exception:
            pass
        return
    close_fn = getattr(stream_iter, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


class _OwnedStreamingResponse(StreamingResponse):
    """StreamingResponse that guarantees stream iterator close, LLM cleanup, and turn ownership release."""

    def __init__(
        self,
        content: AsyncIterator[str],
        *,
        on_close: Callable[[], None],
        on_aclose: Callable[[], Awaitable[None]] | None = None,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str | None = None,
    ) -> None:
        super().__init__(
            content,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
        )
        self._stream_content = content
        self._on_close = on_close
        self._on_aclose = on_aclose

    async def aclose(self) -> None:
        """Deterministically close stream content, async LLM transports, and release hooks."""
        try:
            await _close_stream_iter(self._stream_content)
        finally:
            try:
                if self._on_aclose is not None:
                    await self._on_aclose()
            finally:
                self._on_close()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.aclose()


def _session_owner_sets(job_manager: Any) -> tuple[frozenset[str], frozenset[str]]:
    getter = getattr(job_manager, "session_owner_job_states", None)
    if callable(getter):
        result = getter()
        if isinstance(result, tuple) and len(result) == 2:
            return frozenset(result[0]), frozenset(result[1])
    return frozenset(), frozenset()


@router.get("/auth/session", response_model=AuthSessionResponse)
def auth_session_status(
    request: Request,
    response: Response,
    session_store: InMemorySessionStore = Depends(get_session_store),
) -> AuthSessionResponse:
    """Return current session authentication state without creating cookies or exposing secrets."""
    abuse = get_abuse_protection(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_auth_control_rate(resolve_client_ip(request), action="session")
    response.headers["Cache-Control"] = "no-store"
    auth_mode = session_store.auth_mode
    token = request.cookies.get(SESSION_COOKIE_NAME)
    session = session_store.get_session(token)
    return AuthSessionResponse(
        authenticated=session is not None,
        configured=session_store.is_configured,
        auth_mode=auth_mode,
        auth_kind=session.auth_kind if session is not None else None,
        expires_at=session.expires_at_iso if session is not None else None,
    )


@router.post("/auth/anonymous", response_model=AuthSessionResponse)
def auth_anonymous(
    request: Request,
    response: Response,
    _: None = Depends(verify_same_origin),
    session_store: InMemorySessionStore = Depends(get_session_store),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> AuthSessionResponse | JSONResponse:
    """Create or reuse a fixed-TTL anonymous visitor session in public_demo mode."""
    auth_mode = session_store.auth_mode
    if auth_mode != AUTH_MODE_PUBLIC_DEMO:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            headers={"Cache-Control": "no-store"},
            content={
                "detail": "Anonymous demo sessions are disabled when passphrase mode is active.",
                "code": "anonymous_auth_disabled",
            },
        )

    abuse = get_abuse_protection(request)
    client_ip = resolve_client_ip(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_auth_control_rate(client_ip, action="anonymous")

    response.headers["Cache-Control"] = "no-store"
    existing_token = request.cookies.get(SESSION_COOKIE_NAME)
    existing_session = session_store.get_session(existing_token)
    if existing_session is not None:
        return AuthSessionResponse(
            authenticated=True,
            configured=True,
            auth_mode=auth_mode,
            auth_kind=existing_session.auth_kind,
            expires_at=existing_session.expires_at_iso,
        )

    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_anonymous_bootstrap_rate(client_ip)

    active_owners, owned_owners = _session_owner_sets(job_manager)
    session_id, session = session_store.create_anonymous_session(
        active_owner_ids=active_owners,
        owned_owner_ids=owned_owners,
    )
    set_session_cookie(
        response,
        request,
        session_id,
        max_age=session_store.demo_ttl_seconds,
    )
    return AuthSessionResponse(
        authenticated=True,
        configured=True,
        auth_mode=auth_mode,
        auth_kind=session.auth_kind,
        expires_at=session.expires_at_iso,
    )


@router.post("/auth/login", response_model=AuthSessionResponse)
@sensitive_validation
def auth_login(
    payload: AuthLoginRequest,
    request: Request,
    response: Response,
    _: None = Depends(verify_same_origin),
    session_store: InMemorySessionStore = Depends(get_session_store),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> AuthSessionResponse | JSONResponse:
    """Verify server passphrase in constant time with throttling and issue an HttpOnly cookie."""
    auth_mode = session_store.auth_mode
    if auth_mode != AUTH_MODE_PASSPHRASE:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            headers={"Cache-Control": "no-store"},
            content={
                "detail": "Passphrase login is only enabled when passphrase authentication is configured.",
                "code": "passphrase_auth_disabled",
            },
        )

    abuse = get_abuse_protection(request)
    client_ip = resolve_client_ip(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_login_allowed(client_ip)

    if not session_store.verify_passphrase(payload.passphrase):
        if isinstance(abuse, AbuseProtectionCoordinator):
            abuse.record_login_failure(client_ip)
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            headers={"Cache-Control": "no-store"},
            content={"detail": "Invalid access passphrase.", "code": "invalid_credentials"},
        )

    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.record_login_success(client_ip)
    old_token = request.cookies.get(SESSION_COOKIE_NAME)
    if old_token:
        session_store.invalidate_session(old_token)

    active_owners, owned_owners = _session_owner_sets(job_manager)
    session_id, session = session_store.create_session(
        active_owner_ids=active_owners,
        owned_owner_ids=owned_owners,
    )
    response.headers["Cache-Control"] = "no-store"
    set_session_cookie(
        response,
        request,
        session_id,
        max_age=session_store.ttl_seconds,
    )
    return AuthSessionResponse(
        authenticated=True,
        configured=True,
        auth_mode=auth_mode,
        auth_kind=session.auth_kind,
        expires_at=session.expires_at_iso,
    )


@router.post("/auth/logout", response_model=AuthLogoutResponse)
def auth_logout(
    request: Request,
    response: Response,
    _: None = Depends(verify_same_origin),
    session_store: InMemorySessionStore = Depends(get_session_store),
) -> AuthLogoutResponse:
    """Invalidate any active session token and clear the browser session cookie."""
    abuse = get_abuse_protection(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_auth_control_rate(resolve_client_ip(request), action="logout")
    token = request.cookies.get(SESSION_COOKIE_NAME)
    session_store.invalidate_session(token)
    response.headers["Cache-Control"] = "no-store"
    clear_session_cookie(response, request)
    return AuthLogoutResponse(authenticated=False, message="Signed out.")


def _to_byok_status_response(status_snapshot: ByokCredentialStatus) -> ByokCredentialStatusResponse:
    return ByokCredentialStatusResponse(
        has_key=status_snapshot.has_key,
        key_version=status_snapshot.key_version,
        updated_at=status_snapshot.updated_at_iso,
    )


def _byok_forbidden_response(exc: ByokAccessForbiddenError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        headers={"Cache-Control": "no-store"},
        content={
            "detail": str(exc) or "BYOK credential management is disabled.",
            "code": "byok_disabled",
        },
    )


@router.get("/auth/byok", response_model=ByokCredentialStatusResponse)
@sensitive_validation
def get_byok_credential_status(
    request: Request,
    response: Response,
    session_store: InMemorySessionStore = Depends(get_session_store),
) -> ByokCredentialStatusResponse | JSONResponse:
    """Return non-secret session-scoped BYOK credential status without mutating state or TTL."""
    abuse = get_abuse_protection(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_auth_control_rate(resolve_client_ip(request), action="byok_status")
    response.headers["Cache-Control"] = "no-store"
    token = request.cookies.get(SESSION_COOKIE_NAME)
    try:
        snapshot = session_store.get_byok_status(token)
    except ByokAccessForbiddenError as exc:
        return _byok_forbidden_response(exc)
    return _to_byok_status_response(snapshot)


@router.put("/auth/byok", response_model=ByokCredentialStatusResponse)
@sensitive_validation
def put_byok_credential(
    payload: ByokCredentialRequest,
    request: Request,
    response: Response,
    _: None = Depends(verify_same_origin),
    session_store: InMemorySessionStore = Depends(get_session_store),
) -> ByokCredentialStatusResponse | JSONResponse:
    """Offline-validate and atomically attach or replace a session-scoped BYOK credential."""
    abuse = get_abuse_protection(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_auth_control_rate(resolve_client_ip(request), action="byok_put")
    response.headers["Cache-Control"] = "no-store"
    token = request.cookies.get(SESSION_COOKIE_NAME)
    try:
        snapshot = session_store.set_byok_credential(token, payload.api_key)
    except ByokAccessForbiddenError as exc:
        return _byok_forbidden_response(exc)
    except ByokCredentialValidationError:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            headers={"Cache-Control": "no-store"},
            content={"detail": "Invalid request payload.", "code": "invalid_request"},
        )
    return _to_byok_status_response(snapshot)


@router.delete("/auth/byok", response_model=ByokCredentialStatusResponse)
@sensitive_validation
def delete_byok_credential(
    request: Request,
    response: Response,
    _: None = Depends(verify_same_origin),
    session_store: InMemorySessionStore = Depends(get_session_store),
) -> ByokCredentialStatusResponse | JSONResponse:
    """Atomically clear a session-scoped BYOK credential (idempotent no-op when already empty)."""
    abuse = get_abuse_protection(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_auth_control_rate(resolve_client_ip(request), action="byok_delete")
    response.headers["Cache-Control"] = "no-store"
    token = request.cookies.get(SESSION_COOKIE_NAME)
    try:
        snapshot = session_store.clear_byok_credential(token)
    except ByokAccessForbiddenError as exc:
        return _byok_forbidden_response(exc)
    return _to_byok_status_response(snapshot)


def _to_allowance_response(inspection: QuotaInspection) -> QuotaOperationAllowanceResponse:
    blocking_reason, retry_after = resolve_effective_quota_blocking(inspection)
    dims = [
        QuotaDimensionResponse(
            dimension=st.dimension.value,  # type: ignore[arg-type]
            scope=st.scope,  # type: ignore[arg-type]
            reset_policy=st.reset_policy,
            limit=st.limit,
            used=st.used,
            reserved=st.reserved,
            remaining=st.remaining,
            exhausted=st.exhausted,
            window_seconds=st.window_seconds,
            retry_after_seconds=st.retry_after_seconds,
        )
        for st in inspection.dimensions
    ]
    remaining = min((st.remaining for st in inspection.dimensions), default=0)
    return QuotaOperationAllowanceResponse(
        allowed=inspection.has_remaining_allowance,
        remaining=remaining,
        blocking_reason=blocking_reason.value if blocking_reason is not None else None,
        retry_after_seconds=retry_after,
        dimensions=dims,
    )


@router.get("/quota", response_model=QuotaInfoResponse)
def get_quota_status(
    request: Request,
    response: Response,
    session: AuthenticatedSession = Depends(require_authenticated_session),
    session_store: InMemorySessionStore = Depends(get_session_store),
) -> QuotaInfoResponse:
    """Inspect current applicable Gemini quota allowances without consuming or reserving quota."""
    authorization = _capture_request_authorization(request, session, session_store)
    quota_engine = get_quota_engine(request)
    client_ip = _resolve_quota_client_ip(request)
    subject = QuotaSubject.from_execution_authorization(
        authorization,
        client_ip=client_ip,
    )
    ingest_inspection = quota_engine.inspect(subject, QuotaOperation.GEMINI_INGEST)
    question_inspection = quota_engine.inspect(subject, QuotaOperation.GEMINI_QUESTION)
    tier_a_applies = (
        authorization.auth_kind == "anonymous"
        and authorization.credential_source == "server"
    )
    response.headers["Cache-Control"] = "no-store"
    return QuotaInfoResponse(
        auth_kind=authorization.auth_kind,
        credential_source=authorization.credential_source,
        tier_a_applies=tier_a_applies,
        ingest=_to_allowance_response(ingest_inspection),
        question=_to_allowance_response(question_inspection),
    )


@router.get("/health", response_model=HealthResponse)
def health_check(
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> HealthResponse:
    """Return application health and active model configuration without touching models."""
    active_chat_model = getattr(job_manager, "chat_model", None) or LLM_MODEL
    return HealthResponse(
        status="ok",
        service="ClipSense",
        chat_model=active_chat_model,
        embedding_model=EMBEDDING_MODEL,
        active_jobs=job_manager.active_job_count(),
        persistence_notice="Video indexes live in memory for the active server session.",
    )


@router.post(
    "/videos",
    response_model=ProcessVideoResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def process_video(
    payload: ProcessVideoRequest,
    request: Request,
    _: None = Depends(verify_same_origin),
    session: AuthenticatedSession = Depends(require_authenticated_session),
    session_store: InMemorySessionStore = Depends(get_session_store),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> ProcessVideoResponse | JSONResponse:
    """Validate a YouTube URL/ID and queue background indexing + summarization."""
    if not isinstance(session, AuthenticatedSession):
        raise UnauthenticatedError("Authentication required.")
    token = request.cookies.get(SESSION_COOKIE_NAME)
    try:
        authorization = session_store.capture_execution_authorization(token)
    except (
        ExecutionSessionUnavailableError,
        ExecutionAuthModeIncompatibleError,
        ExecutionCredentialUnavailableError,
    ) as exc:
        raise UnauthenticatedError("Authentication required.") from exc
    if (
        not hmac.compare_digest(authorization.owner_id, session.owner_id)
        or authorization.auth_kind != session.auth_kind
    ):
        raise UnauthenticatedError("Authentication required.")

    quota_engine = get_quota_engine(request)
    quota_subject = QuotaSubject.from_execution_authorization(
        authorization,
        client_ip=_resolve_quota_client_ip(request),
    )
    abuse = get_abuse_protection(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_ingest_rate(authorization.owner_id)
    try:
        create_fn = job_manager.create_job
        supports_owner = _supports_kwarg(create_fn, "owner_id")
        supports_auth = _supports_kwarg(create_fn, "execution_authorization")
        supports_resolver = _supports_kwarg(create_fn, "credential_resolver")
        supports_quota_subject = _supports_kwarg(create_fn, "quota_subject")
        supports_quota_engine = _supports_kwarg(create_fn, "quota_engine")
        if (
            not supports_auth
            or not supports_resolver
            or not supports_quota_subject
            or not supports_quota_engine
        ):
            raise ExecutionCredentialUnavailableError(
                "Execution authorization is unavailable for video ingestion."
            )
        create_kwargs: dict[str, Any] = {
            "execution_authorization": authorization,
            "credential_resolver": session_store.resolve_execution_credentials,
            "quota_subject": quota_subject,
            "quota_engine": quota_engine,
        }
        if supports_owner:
            create_kwargs["owner_id"] = authorization.owner_id
        snapshot = create_fn(payload.url, **create_kwargs)
    except QuotaAdmissionError as exc:
        return _quota_error_response(exc)
    except (ExecutionCredentialUnavailableError, ExecutionOwnershipMismatchError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ExecutionAuthorizationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_safe_detail(exc),
        ) from exc

    return ProcessVideoResponse(
        job_id=snapshot.job_id,
        video_id=snapshot.video_id,
        status=snapshot.status,
        stage=snapshot.stage,
        stage_label=snapshot.stage_label,
        message="Video accepted for background indexing and summarization.",
    )


def _to_summary_coverage_response(snapshot_coverage: object) -> SummaryCoverageResponse | None:
    if snapshot_coverage is None:
        return None
    return SummaryCoverageResponse(
        total_chars=getattr(snapshot_coverage, "total_chars"),
        represented_chars=getattr(snapshot_coverage, "represented_chars"),
        is_sampled=getattr(snapshot_coverage, "is_sampled"),
        window_count=getattr(snapshot_coverage, "window_count"),
        coverage_ratio=getattr(snapshot_coverage, "coverage_ratio"),
        coverage_notice=getattr(snapshot_coverage, "coverage_notice"),
    )


def _to_metadata_response(raw_metadata: object) -> VideoMetadataResponse | None:
    if raw_metadata is None:
        return None
    raw_status = getattr(raw_metadata, "metadata_status", "unavailable")
    status_val: MetadataAvailabilityStatus
    if raw_status == "pending":
        status_val = "pending"
    elif raw_status == "available":
        status_val = "available"
    elif raw_status == "partial":
        status_val = "partial"
    else:
        status_val = "unavailable"
    return VideoMetadataResponse(
        metadata_status=status_val,
        title=getattr(raw_metadata, "title", None),
        channel_name=getattr(raw_metadata, "channel_name", None),
        channel_url=getattr(raw_metadata, "channel_url", None),
        thumbnail_url=getattr(raw_metadata, "thumbnail_url", None),
    )


def _to_source_response(source: RetrievedSource) -> RetrievedSourceResponse:
    return RetrievedSourceResponse(
        rank=source.rank,
        chunk_id=source.chunk_id,
        video_id=source.video_id,
        start_seconds=source.start_seconds,
        end_seconds=source.end_seconds,
        timestamp_status=source.timestamp_status,
        url=source.url,
        snippet=source.snippet,
        char_start=source.char_start,
        char_end=source.char_end,
        alignment_note=source.alignment_note,
    )


@router.get("/videos/{job_id}/status", response_model=VideoStatusResponse)
def get_video_status(
    job_id: str,
    session: AuthenticatedSession = Depends(require_authenticated_session),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> VideoStatusResponse:
    """Return current processing stage, summary (once completed), or sanitized error."""
    if not isinstance(session, AuthenticatedSession):
        raise UnauthenticatedError("Authentication required.")
    extra_secrets = _manager_secrets(job_manager, job_id)
    try:
        status_fn = job_manager.get_status
        snapshot = (
            status_fn(job_id, owner_id=session.owner_id)
            if _supports_kwarg(status_fn, "owner_id")
            else status_fn(job_id)
        )
    except VideoJobNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_safe_detail(exc, extra_secrets),
        ) from exc

    return VideoStatusResponse(
        job_id=snapshot.job_id,
        video_id=snapshot.video_id,
        status=snapshot.status,
        stage=snapshot.stage,
        stage_label=snapshot.stage_label,
        completed_stages=snapshot.completed_stages,
        summary=snapshot.summary,
        summary_coverage=_to_summary_coverage_response(snapshot.summary_coverage),
        summary_status=snapshot.summary_status,
        summary_error=_safe_text(snapshot.summary_error, extra_secrets),
        metadata=_to_metadata_response(snapshot.metadata),
        error=_safe_text(snapshot.error, extra_secrets),
        error_code=getattr(snapshot, "error_code", None),
        created_at=snapshot.created_at,
        updated_at=snapshot.updated_at,
    )


@router.get("/videos/{job_id}/metadata", response_model=VideoMetadataResponse)
def get_video_metadata(
    job_id: str,
    response: Response,
    session: AuthenticatedSession = Depends(require_authenticated_session),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> VideoMetadataResponse | JSONResponse:
    """Return current in-memory metadata snapshot without extra external or AI calls."""
    if not isinstance(session, AuthenticatedSession):
        raise UnauthenticatedError("Authentication required.")
    extra_secrets = _manager_secrets(job_manager, job_id)
    try:
        metadata_fn = job_manager.get_metadata
        metadata = (
            metadata_fn(job_id, owner_id=session.owner_id)
            if _supports_kwarg(metadata_fn, "owner_id")
            else metadata_fn(job_id)
        )
    except _CHAT_HTTP_ERRORS as exc:
        err_resp = _chat_http_error_response(exc, extra_secrets)
        err_resp.headers["Cache-Control"] = "no-store"
        return err_resp

    response.headers["Cache-Control"] = "no-store"
    return _to_metadata_response(metadata) or VideoMetadataResponse(metadata_status="unavailable")


@router.get("/videos/{job_id}/transcript", response_model=TranscriptResponse)
def get_video_transcript(
    job_id: str,
    response: Response,
    session: AuthenticatedSession = Depends(require_authenticated_session),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> TranscriptResponse | JSONResponse:
    """Return retained original transcript segments without triggering refetch or LLM calls."""
    if not isinstance(session, AuthenticatedSession):
        raise UnauthenticatedError("Authentication required.")
    extra_secrets = _manager_secrets(job_manager, job_id)
    try:
        transcript_fn = job_manager.get_transcript
        retained = (
            transcript_fn(job_id, owner_id=session.owner_id)
            if _supports_kwarg(transcript_fn, "owner_id")
            else transcript_fn(job_id)
        )
    except _CHAT_HTTP_ERRORS as exc:
        err_resp = _chat_http_error_response(exc, extra_secrets)
        err_resp.headers["Cache-Control"] = "no-store"
        return err_resp

    segments_out: list[TranscriptSegmentResponse]
    if retained.transcript_status == "timestamped":
        segments_out = [
            TranscriptSegmentResponse(
                index=idx,
                text=seg.text,
                start_seconds=seg.start,
                end_seconds=seg.end,
            )
            for idx, seg in enumerate(retained.segments)
        ]
    elif retained.transcript_status == "text_only":
        if retained.segments:
            segments_out = [
                TranscriptSegmentResponse(
                    index=idx,
                    text=seg.text,
                    start_seconds=None,
                    end_seconds=None,
                )
                for idx, seg in enumerate(retained.segments)
            ]
        elif retained.fallback_text:
            segments_out = [
                TranscriptSegmentResponse(
                    index=0,
                    text=retained.fallback_text,
                    start_seconds=None,
                    end_seconds=None,
                )
            ]
        else:
            segments_out = []
    else:
        segments_out = []

    response.headers["Cache-Control"] = "no-store"
    return TranscriptResponse(
        job_id=job_id,
        video_id=retained.video_id,
        transcript_status=retained.transcript_status,
        language=retained.language,
        language_code=retained.language_code,
        is_generated=retained.is_generated,
        total_segments=len(segments_out),
        transcript_end_seconds=retained.transcript_end_seconds,
        segments=segments_out,
    )


@router.post("/videos/{job_id}/chat", response_model=ChatResponse)
async def ask_video_question(
    job_id: str,
    payload: ChatRequest,
    request: Request,
    _: None = Depends(verify_same_origin),
    session: AuthenticatedSession = Depends(require_authenticated_session),
    session_store: InMemorySessionStore = Depends(get_session_store),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> ChatResponse | JSONResponse:
    """Answer a question against the indexed FAISS pipeline for a completed video job."""
    authorization = _capture_request_authorization(request, session, session_store)
    is_visitor_auth = authorization.credential_source == CREDENTIAL_SOURCE_VISITOR
    extra_secrets = _manager_secrets(job_manager, job_id)
    try:
        _ensure_job_owned_for_request(job_manager, job_id, authorization.owner_id)
    except _CHAT_HTTP_ERRORS as exc:
        return _chat_http_error_response(exc, extra_secrets)

    quota_engine = get_quota_engine(request)
    quota_subject = QuotaSubject.from_execution_authorization(
        authorization,
        client_ip=_resolve_quota_client_ip(request),
    )
    abuse = get_abuse_protection(request)
    permit: ChatConcurrencyPermit | None = None
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_chat_rate(authorization.owner_id)
        permit = abuse.acquire_chat_permit(authorization.owner_id)

    ask_conversational_fn = getattr(job_manager, "ask_conversational_question", None)
    cancellation_event = threading.Event()
    try:
        if (
            not callable(ask_conversational_fn)
            or not _supports_kwarg(ask_conversational_fn, "execution_authorization")
            or not _supports_kwarg(ask_conversational_fn, "credential_resolver")
            or not _supports_kwarg(ask_conversational_fn, "quota_subject")
            or not _supports_kwarg(ask_conversational_fn, "quota_engine")
        ):
            raise ExecutionCredentialUnavailableError(
                "Execution authorization is unavailable for chat."
            )
        conv_kwargs: dict[str, Any] = {
            "history": payload.history,
            "use_session_history": payload.use_session_history,
            "execution_authorization": authorization,
            "credential_resolver": session_store.resolve_execution_credentials,
            "quota_subject": quota_subject,
            "quota_engine": quota_engine,
        }
        if _supports_kwarg(ask_conversational_fn, "cancellation_event"):
            conv_kwargs["cancellation_event"] = cancellation_event
        if _supports_kwarg(ask_conversational_fn, "owner_id"):
            conv_kwargs["owner_id"] = authorization.owner_id
        (
            video_id,
            cleaned_question,
            answer,
            sources,
            is_abstention,
            history_turns_used,
        ) = await run_in_threadpool(
            ask_conversational_fn,
            job_id,
            payload.question,
            **conv_kwargs,
        )
    except _CHAT_HTTP_ERRORS as exc:
        return _chat_http_error_response(exc, extra_secrets, is_visitor=is_visitor_auth)
    except BaseException:
        cancellation_event.set()
        raise
    finally:
        if permit is not None:
            permit.release()

    history_status: HistoryStatus = (
        "committed"
        if payload.history is None and payload.use_session_history
        else "not_requested"
    )
    return ChatResponse(
        job_id=job_id,
        video_id=video_id,
        question=cleaned_question,
        answer=answer,
        sources=[_to_source_response(src) for src in sources],
        source_basis="retrieved_context",
        is_abstention=is_abstention,
        history_turns_used=history_turns_used,
        history_status=history_status,
    )


@router.post("/videos/{job_id}/chat/stream", response_model=None)
async def stream_video_question(
    job_id: str,
    payload: ChatRequest,
    request: Request,
    _: None = Depends(verify_same_origin),
    session: AuthenticatedSession = Depends(require_authenticated_session),
    session_store: InMemorySessionStore = Depends(get_session_store),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> StreamingResponse | JSONResponse:
    """Stream a grounded single-retrieval RAG answer incrementally over Server-Sent Events."""
    authorization = _capture_request_authorization(request, session, session_store)
    is_visitor_auth = authorization.credential_source == CREDENTIAL_SOURCE_VISITOR
    resolve_creds = session_store.resolve_execution_credentials
    extra_secrets = _manager_secrets(job_manager, job_id)
    try:
        _ensure_job_owned_for_request(job_manager, job_id, authorization.owner_id)
    except _CHAT_HTTP_ERRORS as exc:
        return _chat_http_error_response(exc, extra_secrets)

    quota_engine = get_quota_engine(request)
    quota_subject = QuotaSubject.from_execution_authorization(
        authorization,
        client_ip=_resolve_quota_client_ip(request),
    )
    abuse = get_abuse_protection(request)
    permit: ChatConcurrencyPermit | None = None
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_chat_rate(authorization.owner_id)
        permit = abuse.acquire_chat_permit(authorization.owner_id)

    cancellation_event = threading.Event()
    prepared_holder: list[Any] = []
    prepare_fn = getattr(job_manager, "prepare_conversational_stream", None)
    if (
        not callable(prepare_fn)
        or not _supports_kwarg(prepare_fn, "execution_authorization")
        or not _supports_kwarg(prepare_fn, "credential_resolver")
        or not _supports_kwarg(prepare_fn, "quota_subject")
        or not _supports_kwarg(prepare_fn, "quota_engine")
    ):
        if permit is not None:
            permit.release()
        return _chat_http_error_response(
            ExecutionCredentialUnavailableError(
                "Execution authorization is unavailable for chat streaming."
            ),
            extra_secrets,
        )
    prepare_kwargs: dict[str, Any] = {
        "history": payload.history,
        "use_session_history": payload.use_session_history,
        "execution_authorization": authorization,
        "credential_resolver": resolve_creds,
        "quota_subject": quota_subject,
        "quota_engine": quota_engine,
    }
    if _supports_kwarg(prepare_fn, "cancellation_event"):
        prepare_kwargs["cancellation_event"] = cancellation_event
    if _supports_kwarg(prepare_fn, "prepared_holder"):
        prepare_kwargs["prepared_holder"] = prepared_holder
    if _supports_kwarg(prepare_fn, "owner_id"):
        prepare_kwargs["owner_id"] = authorization.owner_id
    try:
        prepared_job = await run_in_threadpool(
            prepare_fn,
            job_id,
            payload.question,
            **prepare_kwargs,
        )
    except _CHAT_HTTP_ERRORS as exc:
        if permit is not None:
            permit.release()
        return _chat_http_error_response(exc, extra_secrets, is_visitor=is_visitor_auth)
    except BaseException:
        cancellation_event.set()
        try:
            try:
                for held in prepared_holder:
                    held_prepared = getattr(held, "prepared_stream", None)
                    held_llm = getattr(held_prepared, "llm", None) if held_prepared is not None else None
                    if held_llm is not None:
                        await close_operation_client_async(held_llm, suppress_errors=True)
            finally:
                try:
                    release_fn = getattr(job_manager, "release_chat_turn", None)
                    if callable(release_fn):
                        for held in prepared_holder:
                            release_fn(held.job_id, held.job_ref, held.owner_token)
                finally:
                    release_stream_fn = getattr(job_manager, "release_stream_resources", None)
                    if callable(release_stream_fn):
                        for held in prepared_holder:
                            if _supports_kwarg(release_stream_fn, "suppress_errors"):
                                release_stream_fn(held, suppress_errors=True)
                            else:
                                release_stream_fn(held)
        finally:
            if permit is not None:
                permit.release()
        raise

    attach_permit_fn = getattr(job_manager, "attach_stream_permit", None)
    if callable(attach_permit_fn) and permit is not None:
        attach_permit_fn(prepared_job, permit)

    all_secrets = tuple(dict.fromkeys((*extra_secrets, *prepared_job.secrets)))
    ownership_released = False
    stream_cleanup_released = False
    release_lock = threading.Lock()

    def _release_ownership() -> None:
        nonlocal ownership_released
        with release_lock:
            if ownership_released:
                return
            ownership_released = True
        release_fn = getattr(job_manager, "release_chat_turn", None)
        if callable(release_fn):
            release_fn(
                prepared_job.job_id,
                prepared_job.job_ref,
                getattr(prepared_job, "owner_token", None),
            )

    def _release_stream_cleanup(*, suppress_errors: bool | None = None) -> None:
        nonlocal stream_cleanup_released
        with release_lock:
            if stream_cleanup_released:
                return
        release_stream_fn = getattr(job_manager, "release_stream_resources", None)
        if callable(release_stream_fn):
            if suppress_errors is not None and _supports_kwarg(release_stream_fn, "suppress_errors"):
                released = release_stream_fn(prepared_job, suppress_errors=suppress_errors)
            else:
                released = release_stream_fn(prepared_job)
            if released is True or not getattr(prepared_job, "stream_cleanup_token", None):
                with release_lock:
                    stream_cleanup_released = True
            return
        prepared = getattr(prepared_job, "prepared_stream", None)
        llm_obj = getattr(prepared, "llm", None) if prepared is not None else None
        if llm_obj is not None:
            close_operation_client_sync(llm_obj, suppress_errors=suppress_errors)
        with release_lock:
            stream_cleanup_released = True

    async def _close_prepared_stream_llm_async() -> None:
        prepared = getattr(prepared_job, "prepared_stream", None)
        llm_obj = getattr(prepared, "llm", None) if prepared is not None else None
        if llm_obj is None:
            return
        await close_operation_client_async(llm_obj)

    def _release_stream_resources(*, suppress_errors: bool | None = None) -> None:
        try:
            _release_ownership()
        finally:
            try:
                _release_stream_cleanup(suppress_errors=suppress_errors)
            finally:
                if permit is not None:
                    permit.release()

    def _finalize_route_stream_resources() -> None:
        try:
            _release_stream_resources(suppress_errors=True)
        except Exception:
            pass

    # Gate A (pre-header): reject authorization changes during prepare handoff
    # before Starlette commits HTTP 200 SSE headers.
    if getattr(prepared_job, "prepared_stream", None) is not None:
        try:
            _revalidate_authorization(authorization, resolve_creds)
        except ExecutionAuthorizationError as exc:
            try:
                await _close_prepared_stream_llm_async()
            finally:
                _release_stream_resources(suppress_errors=True)
            return _chat_http_error_response(exc, all_secrets, is_visitor=is_visitor_auth)

    async def event_stream() -> AsyncIterator[str]:
        prepared = prepared_job.prepared_stream
        tracker = StreamCompletionTracker(
            strict_completion=(
                prepared is not None
                and (
                    getattr(prepared, "strict_completion", False) is True
                    or requires_strict_provider_completion(prepared.llm)
                )
            )
        )
        terminal_sent = False
        stream_iter: AsyncIterator[object] | None = None
        chunks: list[str] = []
        try:
            mark_active_fn = getattr(job_manager, "mark_stream_active", None)
            if callable(mark_active_fn):
                if not mark_active_fn(
                    prepared_job,
                    cancellation_event=cancellation_event,
                    task=asyncio.current_task(),
                ):
                    return

            # Gate B (post-header, pre-sources): do not emit sources if auth went stale
            # between returning _OwnedStreamingResponse and entering event_stream().
            if prepared is not None:
                _revalidate_authorization(authorization, resolve_creds)

            yield _format_sse_event(
                "sources",
                {
                    "sources": [
                        _to_source_response(src).model_dump()
                        for src in prepared_job.sources
                    ],
                    "source_basis": "retrieved_context",
                },
            )

            if await request.is_disconnected() or cancellation_event.is_set():
                return

            if prepared is not None:
                # Gate C (final dispatch boundary): synchronous check immediately before
                # constructing and starting the lazy astream() iterator (no awaits between).
                _revalidate_authorization(authorization, resolve_creds)
                stream_iter = prepared.llm.astream(prepared.prompt_value)
                async for chunk in stream_iter:
                    if await request.is_disconnected() or cancellation_event.is_set():
                        return
                    delta = tracker.process_chunk(chunk)
                    if delta == "":
                        continue
                    chunks.append(delta)
                    yield _format_sse_event("token", {"delta": delta})
            elif prepared_job.fallback_answer is not None:
                if prepared_job.fallback_answer != "":
                    chunks.append(prepared_job.fallback_answer)
                    yield _format_sse_event(
                        "token",
                        {"delta": prepared_job.fallback_answer},
                    )

            if await request.is_disconnected() or cancellation_event.is_set():
                return

            full_answer = tracker.finalize("".join(chunks))
            is_abstention = detect_answer_abstention(full_answer)

            if prepared_job.should_commit_history:
                commit_fn = job_manager.commit_chat_turn
                if _supports_kwarg(commit_fn, "owner_token"):
                    committed = commit_fn(
                        prepared_job.job_id,
                        prepared_job.job_ref,
                        prepared_job.request_epoch,
                        prepared_job.cleaned_question,
                        full_answer,
                        owner_token=getattr(prepared_job, "owner_token", None),
                    )
                else:
                    committed = commit_fn(
                        prepared_job.job_id,
                        prepared_job.job_ref,
                        prepared_job.request_epoch,
                        prepared_job.cleaned_question,
                        full_answer,
                    )
                _release_ownership()
                if not committed:
                    if not terminal_sent:
                        terminal_sent = True
                        yield _format_sse_event(
                            "error",
                            {
                                "detail": "Conversation state changed before this turn could be saved.",
                                "code": "history_invalidated",
                            },
                        )
                    return
                history_status: HistoryStatus = "committed"
            else:
                _release_ownership()
                history_status = "not_requested"

            if not terminal_sent:
                terminal_sent = True
                yield _format_sse_event(
                    "done",
                    {
                        "job_id": prepared_job.job_id,
                        "video_id": prepared_job.video_id,
                        "question": prepared_job.cleaned_question,
                        "answer": full_answer,
                        "is_abstention": is_abstention,
                        "history_turns_used": prepared_job.history_turns_used,
                        "history_status": history_status,
                    },
                )
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except ProviderCompletionError as exc:
            if not terminal_sent:
                terminal_sent = True
                yield _format_sse_event(
                    "error",
                    {
                        "detail": _safe_detail(exc, all_secrets),
                        "code": exc.code,
                    },
                )
        except EmptyLLMResponseError as exc:
            if not terminal_sent:
                terminal_sent = True
                yield _format_sse_event(
                    "error",
                    {
                        "detail": _safe_detail(exc, all_secrets),
                        "code": "empty_response",
                    },
                )
        except ExecutionAuthorizationError as exc:
            if not terminal_sent:
                terminal_sent = True
                _http_status, code, safe_msg = _execution_auth_error_status_code_and_detail(exc)
                yield _format_sse_event(
                    "error",
                    {
                        "detail": safe_msg,
                        "code": code,
                    },
                )
        except GeminiAPIError as exc:
            if not terminal_sent:
                terminal_sent = True
                detail = _safe_gemini_detail(
                    exc,
                    all_secrets,
                    is_visitor=is_visitor_auth,
                    operation="chat generation",
                )
                _http_status, code = _gemini_error_status_and_code(
                    exc,
                    detail,
                    is_visitor=is_visitor_auth,
                )
                yield _format_sse_event(
                    "error",
                    {
                        "detail": detail,
                        "code": code,
                    },
                )
        except GEMINI_API_EXCEPTIONS as exc:
            if not terminal_sent:
                terminal_sent = True
                wrapped = to_gemini_api_error(exc, "chat generation", all_secrets)
                detail = _safe_gemini_detail(
                    wrapped,
                    all_secrets,
                    is_visitor=is_visitor_auth,
                    operation="chat generation",
                )
                _http_status, code = _gemini_error_status_and_code(
                    wrapped,
                    detail,
                    is_visitor=is_visitor_auth,
                )
                yield _format_sse_event(
                    "error",
                    {
                        "detail": detail,
                        "code": code,
                    },
                )
        except Exception:
            if not terminal_sent:
                terminal_sent = True
                yield _format_sse_event(
                    "error",
                    {
                        "detail": "Unexpected error during chat streaming.",
                        "code": "internal_error",
                    },
                )
        finally:
            try:
                await _close_stream_iter(stream_iter)
            finally:
                try:
                    await _close_prepared_stream_llm_async()
                finally:
                    _release_stream_resources()

    try:
        stream_gen = event_stream()
        weakref.finalize(stream_gen, _finalize_route_stream_resources)
        return _OwnedStreamingResponse(
            stream_gen,
            on_close=_release_stream_resources,
            on_aclose=_close_prepared_stream_llm_async,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )
    except BaseException:
        try:
            await _close_prepared_stream_llm_async()
        finally:
            _release_stream_resources()
        raise


@router.post("/videos/{job_id}/chat/reset", response_model=ChatResetResponse)
def reset_video_chat(
    job_id: str,
    request: Request,
    _: None = Depends(verify_same_origin),
    session: AuthenticatedSession = Depends(require_authenticated_session),
    job_manager: VideoJobManager = Depends(get_job_manager),
) -> ChatResetResponse:
    """Clear bounded in-memory conversation history for a video job."""
    if not isinstance(session, AuthenticatedSession):
        raise UnauthenticatedError("Authentication required.")
    extra_secrets = _manager_secrets(job_manager, job_id)
    try:
        _ensure_job_owned_for_request(job_manager, job_id, session.owner_id)
    except VideoJobNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_safe_detail(exc, extra_secrets),
        ) from exc

    abuse = get_abuse_protection(request)
    if isinstance(abuse, AbuseProtectionCoordinator):
        abuse.check_reset_rate(session.owner_id)

    try:
        reset_fn = job_manager.reset_chat_history
        video_id, cleared_turns = (
            reset_fn(job_id, owner_id=session.owner_id)
            if _supports_kwarg(reset_fn, "owner_id")
            else reset_fn(job_id)
        )
    except VideoJobNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=_safe_detail(exc, extra_secrets),
        ) from exc

    return ChatResetResponse(
        job_id=job_id,
        video_id=video_id,
        cleared_turns=cleared_turns,
        message=(
            f"Cleared {cleared_turns} conversation turn(s)."
            if cleared_turns > 0
            else "Conversation history was already empty."
        ),
    )

