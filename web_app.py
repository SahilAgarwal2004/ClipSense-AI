"""FastAPI application entrypoint serving the ClipSense API and web frontend."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
import ipaddress
import logging
import math
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.auth import (
    AuthConfigurationError,
    CsrfOriginError,
    InMemorySessionStore,
    UnauthenticatedError,
)
from backend.jobs import QuotaAdmissionError, VideoJobManager
from backend.quota import QuotaAccountingEngine
from backend.rate_limit import (
    TRUST_PROXY_HEADERS_ENV,
    TRUSTED_PROXY_IPS_ENV,
    AbuseProtectionCoordinator,
    RateLimitExceededError,
    RequestBodyTooLargeError,
    get_request_limits,
    parse_env_bool,
    parse_env_int,
)
from backend.routes import is_sensitive_validation_request, router as api_router

_ROOT_DIR = Path(__file__).resolve().parent
_FRONTEND_DIR = _ROOT_DIR / "frontend"

ENABLE_HSTS_ENV = "CLIPSENSE_ENABLE_HSTS"
HSTS_MAX_AGE_SECONDS_ENV = "CLIPSENSE_HSTS_MAX_AGE_SECONDS"
DEFAULT_HSTS_MAX_AGE_SECONDS = 31_536_000
DEFAULT_SESSION_CLEANUP_INTERVAL_SECONDS = 60.0
DEFAULT_STREAM_CLEANUP_INTERVAL_SECONDS = 30.0
_NO_STORE_HEADER = {"Cache-Control": "no-store"}
_SENSITIVE_BODY_LIMIT_PATHS = frozenset({"/api/auth/login", "/api/auth/byok"})
_REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
_logger = logging.getLogger(__name__)


def _is_sensitive_path(path: object) -> bool:
    """Return True when path (ignoring trailing slashes) targets a sensitive credential endpoint."""
    if not isinstance(path, str):
        return False
    normalized = path.rstrip("/") or "/"
    return normalized in _SENSITIVE_BODY_LIMIT_PATHS

CLIPSENSE_CONTENT_SECURITY_POLICY = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "style-src-elem 'self'; "
    "img-src 'self' https://i.ytimg.com https://i9.ytimg.com https://img.youtube.com; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "form-action 'self'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'; "
    "object-src 'none'"
)
CLIPSENSE_PERMISSIONS_POLICY = (
    "camera=(), microphone=(), geolocation=(), payment=(), usb=()"
)
_ALLOWED_STATIC_ROOT_FILES = frozenset({"app.js", "export.js", "math.js", "styles.css"})
_ALLOWED_STATIC_SUBDIRS = frozenset({"assets", "vendor"})


def _parse_trusted_proxy_cidrs(
    raw: str,
) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for item in raw.split(","):
        candidate = item.strip()
        if not candidate:
            continue
        try:
            networks.append(ipaddress.ip_network(candidate, strict=False))
        except ValueError:
            continue
    return tuple(networks)


def _header_value(
    headers: Sequence[tuple[bytes, bytes]] | None,
    name: bytes,
) -> str:
    target = name.lower()
    for hdr_name, hdr_val in headers or ():
        if hdr_name.lower() == target:
            try:
                return hdr_val.decode("latin-1")
            except UnicodeDecodeError:
                return ""
    return ""


def _is_trusted_https_scope(scope: Scope) -> bool:
    """Emit HSTS only on native HTTPS or an explicitly trusted reverse-proxy HTTPS hop."""
    if str(scope.get("scheme", "")).lower() == "https":
        return True
    if not parse_env_bool(TRUST_PROXY_HEADERS_ENV, False):
        return False
    trusted_raw = os.getenv(TRUSTED_PROXY_IPS_ENV, "").strip()
    if not trusted_raw:
        # Require explicit trusted proxy IP/CIDR configuration before trusting X-Forwarded-Proto for HSTS.
        return False
    trusted_networks = _parse_trusted_proxy_cidrs(trusted_raw)
    if not trusted_networks:
        return False
    client = scope.get("client")
    peer_host = client[0].strip() if isinstance(client, tuple) and client and isinstance(client[0], str) else ""
    try:
        peer_ip = ipaddress.ip_address(peer_host)
    except ValueError:
        return False
    if not any(peer_ip in net for net in trusted_networks):
        return False
    forwarded_proto = _header_value(scope.get("headers"), b"x-forwarded-proto")
    first_proto = forwarded_proto.split(",")[0].strip().lower()
    return first_proto == "https"


class _SecurityHeadersMiddleware:
    """Pure ASGI middleware applying defensive HTTP security headers without buffering SSE."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        include_hsts = parse_env_bool(ENABLE_HSTS_ENV, False) and _is_trusted_https_scope(scope)
        is_sensitive = _is_sensitive_path(scope.get("path"))
        hsts_max_age = parse_env_int(
            HSTS_MAX_AGE_SECONDS_ENV,
            DEFAULT_HSTS_MAX_AGE_SECONDS,
            min_value=60,
            max_value=63_072_000,
        )

        async def _send_with_security_headers(message: Message) -> None:
            if message.get("type") == "http.response.start":
                headers: list[tuple[bytes, bytes]] = list(message.get("headers") or ())
                existing = {name.lower() for name, _val in headers}

                defaults: list[tuple[bytes, bytes]] = [
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"strict-origin-when-cross-origin"),
                    (b"permissions-policy", CLIPSENSE_PERMISSIONS_POLICY.encode("ascii")),
                    (b"content-security-policy", CLIPSENSE_CONTENT_SECURITY_POLICY.encode("ascii")),
                ]
                if is_sensitive and message.get("status") in _REDIRECT_STATUS_CODES:
                    defaults.append((b"cache-control", b"no-store"))
                if include_hsts:
                    defaults.append(
                        (
                            b"strict-transport-security",
                            f"max-age={hsts_max_age}; includeSubDomains".encode("ascii"),
                        )
                    )

                for hdr_name, hdr_value in defaults:
                    if hdr_name not in existing:
                        headers.append((hdr_name, hdr_value))
                        existing.add(hdr_name)

                updated_message = dict(message)
                updated_message["headers"] = headers
                await send(updated_message)
                return

            await send(message)

        await self.app(scope, receive, _send_with_security_headers)


class _HardenedStaticFiles(StaticFiles):
    """StaticFiles mount restricted to verified production assets, excluding /static/tests/."""

    def __init__(self, *, directory: Path, **kwargs: object) -> None:
        super().__init__(directory=str(directory), **kwargs)  # type: ignore[arg-type]
        self._frontend_root = directory.resolve()
        self._tests_root = (directory / "tests").resolve()

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        cleaned = path.replace("\\", "/")
        if not cleaned or cleaned.startswith("/") or cleaned == ".":
            return "", None
        parts = [part for part in cleaned.split("/") if part]
        if not parts:
            return "", None
        if any(part.startswith(".") or part in {"..", "tests"} for part in parts):
            return "", None
        if parts[-1].lower().endswith(".mjs"):
            return "", None
        if len(parts) == 1:
            if parts[0] not in _ALLOWED_STATIC_ROOT_FILES:
                return "", None
        elif parts[0] not in _ALLOWED_STATIC_SUBDIRS:
            return "", None

        full_path, stat_result = super().lookup_path(path)
        if not full_path:
            return "", None
        resolved = Path(full_path).resolve()
        if resolved == self._tests_root or self._tests_root in resolved.parents:
            return "", None
        if resolved != self._frontend_root and self._frontend_root not in resolved.parents:
            return "", None
        return full_path, stat_result


class _RequestBodyLimitMiddleware:
    """Pure ASGI HTTP request-body byte-cap guard that never buffers SSE responses."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        if method in {"GET", "HEAD", "OPTIONS", "DELETE"}:
            await self.app(scope, receive, send)
            return

        max_bytes = get_request_limits().max_body_bytes
        content_length_raw: bytes | None = None
        for header_name, header_value in scope.get("headers") or ():
            if header_name.lower() == b"content-length":
                content_length_raw = header_value
                break

        if content_length_raw is not None:
            try:
                content_length = int(content_length_raw.decode("ascii").strip())
            except (UnicodeDecodeError, ValueError):
                content_length = -1
            if content_length < 0:
                resp = JSONResponse(
                    status_code=400,
                    headers=_NO_STORE_HEADER if _is_sensitive_path(scope.get("path")) else None,
                    content={
                        "detail": "Invalid Content-Length header.",
                        "code": "invalid_content_length",
                    },
                )
                await resp(scope, receive, send)
                return
            if content_length > max_bytes:
                resp = JSONResponse(
                    status_code=413,
                    headers=_NO_STORE_HEADER if _is_sensitive_path(scope.get("path")) else None,
                    content={
                        "detail": f"Request body exceeds maximum allowed size of {max_bytes} bytes.",
                        "code": "payload_too_large",
                    },
                )
                await resp(scope, receive, send)
                return

        received_bytes = 0
        response_started = False
        too_large_error: RequestBodyTooLargeError | None = None

        async def _bounded_receive() -> Message:
            nonlocal received_bytes, too_large_error
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body", b"") or b""
                received_bytes += len(chunk)
                if received_bytes > max_bytes:
                    too_large_error = RequestBodyTooLargeError(max_bytes)
                    raise too_large_error
            return message

        async def _tracking_send(message: Message) -> None:
            nonlocal response_started
            if too_large_error is not None and not response_started:
                # Suppress downstream body-parse 400 generated after aborting _bounded_receive.
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, _bounded_receive, _tracking_send)
        except RequestBodyTooLargeError as exc:
            if response_started:
                raise
            too_large_error = exc

        if too_large_error is not None and not response_started:
            resp = JSONResponse(
                status_code=413,
                headers=_NO_STORE_HEADER if _is_sensitive_path(scope.get("path")) else None,
                content={"detail": str(too_large_error), "code": "payload_too_large"},
            )
            await resp(scope, receive, send)


async def _session_cleanup_loop(
    session_store: InMemorySessionStore,
    quota_engine: QuotaAccountingEngine | None,
    interval_seconds: float,
    stop_event: asyncio.Event,
) -> None:
    """Periodically prune expired sessions and safely reclaim stale quota records."""
    failure_warned = False
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            break
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            break
        try:
            prune_fn = getattr(session_store, "prune_expired", None)
            if callable(prune_fn):
                prune_fn()
            if isinstance(quota_engine, QuotaAccountingEngine):
                quota_engine.prune_expired()
                active_owners_fn = getattr(session_store, "active_owner_ids", None)
                if callable(active_owners_fn):
                    # Strict non-nested watermark ordering required by Task 4A.1 F2:
                    # 1. Capture generation watermark BEFORE snapshotting active owners.
                    before_gen = quota_engine.current_generation()
                    # 2. Snapshot active owners under session_store lock only.
                    active_owners = active_owners_fn()
                    # 3. Prune strictly older inactive owners under quota lock only.
                    quota_engine.prune_inactive_sessions(
                        active_owners,
                        before_generation=before_gen,
                    )
        except Exception:
            if not failure_warned:
                _logger.warning("Periodic session cleanup failed; retrying on next interval.")
                failure_warned = True
            continue
        failure_warned = False


def _validate_cleanup_interval(
    value: float | None,
    *,
    default: float,
    name: str,
) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite non-negative number.")
    interval = float(value)
    if not math.isfinite(interval) or interval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return interval


async def _stream_cleanup_loop(
    job_manager: VideoJobManager,
    interval_seconds: float,
    stop_event: asyncio.Event,
) -> None:
    """Periodically reclaim exited stream transports awaiting async closure."""
    failure_warned = False
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_seconds)
            break
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            break
        try:
            reclaim_fn = getattr(job_manager, "aclose_pending_streams", None)
            if callable(reclaim_fn):
                await reclaim_fn()
        except asyncio.CancelledError:
            break
        except Exception:
            if not failure_warned:
                _logger.warning("Periodic stream cleanup failed; retrying on next interval.")
                failure_warned = True
            continue
        failure_warned = False


def create_app(
    job_manager: VideoJobManager | None = None,
    session_store: InMemorySessionStore | None = None,
    abuse_protection: AbuseProtectionCoordinator | None = None,
    quota_engine: QuotaAccountingEngine | None = None,
    session_cleanup_interval_seconds: float | None = None,
    stream_cleanup_interval_seconds: float | None = None,
) -> FastAPI:
    """Create the FastAPI application with API routes and static frontend assets."""
    owns_manager = job_manager is None
    owns_session_store = session_store is None
    owns_abuse_protection = abuse_protection is None
    cleanup_interval = _validate_cleanup_interval(
        session_cleanup_interval_seconds,
        default=DEFAULT_SESSION_CLEANUP_INTERVAL_SECONDS,
        name="session_cleanup_interval_seconds",
    )
    stream_cleanup_interval = _validate_cleanup_interval(
        stream_cleanup_interval_seconds,
        default=DEFAULT_STREAM_CLEANUP_INTERVAL_SECONDS,
        name="stream_cleanup_interval_seconds",
    )
    initial_abuse_protection = (
        abuse_protection if abuse_protection is not None else AbuseProtectionCoordinator()
    )
    initial_quota_engine = (
        quota_engine if quota_engine is not None else QuotaAccountingEngine()
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
        manager = job_manager if job_manager is not None else VideoJobManager()
        active_sessions = (
            session_store if session_store is not None else InMemorySessionStore()
        )
        # Validate auth mode and canonical public origin configuration at application startup.
        _ = active_sessions.auth_mode
        _ = active_sessions.public_origin
        application.state.job_manager = manager
        application.state.session_store = active_sessions
        application.state.abuse_protection = initial_abuse_protection
        application.state.quota_engine = initial_quota_engine
        add_listener_fn = getattr(active_sessions, "add_owner_removed_listener", None)
        remove_listener_fn = getattr(active_sessions, "remove_owner_removed_listener", None)
        owner_removed_cb = initial_quota_engine.remove_session
        listener_registered = False
        if callable(add_listener_fn):
            add_listener_fn(owner_removed_cb)
            listener_registered = True
        cleanup_stop = asyncio.Event()
        cleanup_task: asyncio.Task[None] | None = None
        if cleanup_interval > 0.0 and callable(getattr(active_sessions, "prune_expired", None)):
            cleanup_task = asyncio.create_task(
                _session_cleanup_loop(
                    active_sessions,
                    initial_quota_engine,
                    cleanup_interval,
                    cleanup_stop,
                )
            )
            application.state.session_cleanup_task = cleanup_task
        else:
            application.state.session_cleanup_task = None
        stream_cleanup_stop = asyncio.Event()
        stream_cleanup_task: asyncio.Task[None] | None = None
        if stream_cleanup_interval > 0.0 and callable(
            getattr(manager, "aclose_pending_streams", None)
        ):
            stream_cleanup_task = asyncio.create_task(
                _stream_cleanup_loop(manager, stream_cleanup_interval, stream_cleanup_stop)
            )
            application.state.stream_cleanup_task = stream_cleanup_task
        else:
            application.state.stream_cleanup_task = None
        try:
            yield
        finally:
            try:
                if cleanup_task is not None:
                    cleanup_stop.set()
                    if not cleanup_task.done():
                        cleanup_task.cancel()
                    try:
                        await cleanup_task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        _logger.warning(
                            "Periodic session cleanup task exited with an error during shutdown."
                        )
                    finally:
                        application.state.session_cleanup_task = None
            finally:
                try:
                    if stream_cleanup_task is not None:
                        stream_cleanup_stop.set()
                        if not stream_cleanup_task.done():
                            stream_cleanup_task.cancel()
                        try:
                            await stream_cleanup_task
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            _logger.warning(
                                "Periodic stream cleanup task exited with an error during shutdown."
                            )
                        finally:
                            application.state.stream_cleanup_task = None
                finally:
                    try:
                        if listener_registered and callable(remove_listener_fn):
                            remove_listener_fn(owner_removed_cb)
                    finally:
                        try:
                            if owns_abuse_protection:
                                initial_abuse_protection.clear_all()
                        finally:
                            try:
                                if owns_session_store:
                                    active_sessions.clear_all()
                            finally:
                                if owns_manager:
                                    ashutdown_fn = getattr(manager, "ashutdown", None)
                                    if callable(ashutdown_fn):
                                        await ashutdown_fn()
                                    else:
                                        manager.shutdown()

    application = FastAPI(
        title="ClipSense",
        description="AI-Powered YouTube Video Summarization & QA System",
        version="0.1.0",
        lifespan=lifespan,
    )
    if job_manager is not None:
        application.state.job_manager = job_manager
    if session_store is not None:
        application.state.session_store = session_store
    application.state.abuse_protection = initial_abuse_protection
    application.state.quota_engine = initial_quota_engine
    application.add_middleware(_RequestBodyLimitMiddleware)
    application.add_middleware(_SecurityHeadersMiddleware)

    @application.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        resp = await http_exception_handler(request, exc)
        if is_sensitive_validation_request(request) or _is_sensitive_path(request.scope.get("path")):
            resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    @application.exception_handler(RequestValidationError)
    async def _request_validation_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        if is_sensitive_validation_request(request):
            return JSONResponse(
                status_code=422,
                headers={"Cache-Control": "no-store"},
                content={
                    "detail": "Invalid request payload.",
                    "code": "invalid_request",
                },
            )
        return await request_validation_exception_handler(request, exc)

    @application.exception_handler(RateLimitExceededError)
    async def _rate_limit_handler(
        _request: Request, exc: RateLimitExceededError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            headers={
                "Retry-After": str(exc.retry_after_seconds),
                "Cache-Control": "no-store",
            },
            content={"detail": str(exc), "code": exc.code},
        )

    @application.exception_handler(QuotaAdmissionError)
    async def _quota_admission_handler(
        _request: Request, exc: QuotaAdmissionError
    ) -> JSONResponse:
        headers: dict[str, str] = {"Cache-Control": "no-store"}
        if exc.retry_after_seconds is not None:
            headers["Retry-After"] = str(exc.retry_after_seconds)
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content={"detail": str(exc), "code": exc.code},
        )

    @application.exception_handler(UnauthenticatedError)
    async def _unauthenticated_handler(
        request: Request, exc: UnauthenticatedError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=401,
            headers=_NO_STORE_HEADER if is_sensitive_validation_request(request) else None,
            content={"detail": str(exc) or "Authentication required.", "code": "unauthenticated"},
        )

    @application.exception_handler(CsrfOriginError)
    async def _csrf_handler(request: Request, exc: CsrfOriginError) -> JSONResponse:
        return JSONResponse(
            status_code=403,
            headers=_NO_STORE_HEADER if is_sensitive_validation_request(request) else None,
            content={
                "detail": str(exc) or "Cross-origin state-changing request rejected.",
                "code": "csrf_origin_mismatch",
            },
        )

    @application.exception_handler(AuthConfigurationError)
    async def _auth_config_handler(
        request: Request, exc: AuthConfigurationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            headers=_NO_STORE_HEADER if is_sensitive_validation_request(request) else None,
            content={
                "detail": str(exc) or "Access passphrase is not configured on the server.",
                "code": "auth_not_configured",
            },
        )

    application.include_router(api_router)
    application.mount("/static", _HardenedStaticFiles(directory=_FRONTEND_DIR), name="static")

    @application.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(str(_FRONTEND_DIR / "index.html"))

    return application


app = create_app()


def main() -> None:
    """Run the local ClipSense web server."""
    uvicorn.run("web_app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
