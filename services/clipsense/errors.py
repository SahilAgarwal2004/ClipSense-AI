"""Shared error types and secret-redaction helpers for Gemini calls."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
import os
import re
from urllib.parse import quote

from google.genai.errors import APIError, ClientError, ServerError
import httpx
import httpx2
from langchain_core.exceptions import (
    LangChainException,
    ModelAPIError,
    ModelAuthenticationError,
    ModelInvalidRequestError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
)
from langchain_google_genai.embeddings import GoogleGenerativeAIError
from pydantic import SecretStr

_KEY_QUERY_PATTERN = re.compile(r"([?&](?:api_)?key=)[^&\s\"']+", re.IGNORECASE)
_HEADER_KEY_PATTERN = re.compile(
    r"((?:x-goog-api-key|x-api-key)['\"\s:=]+)[^\s'\",}]+",
    re.IGNORECASE,
)
_BEARER_PATTERN = re.compile(r"(\bBearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_GOOGLE_API_KEY_PATTERN = re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b")
_STATUS_504_PATTERN = re.compile(r"\b504\b")
_DEADLINE_EXCEEDED_HINT = (
    "The request exceeded the configured server deadline. "
    "You can adjust GEMINI_REQUEST_TIMEOUT, or retry later as temporary Gemini "
    "service latency may also cause this error."
)

_AUTH_ERROR_REASONS = frozenset(
    {
        "API_KEY_INVALID",
        "API_KEY_EXPIRED",
        "API_KEY_SERVICE_BLOCKED",
        "API_KEY_HTTP_REFERRER_BLOCKED",
        "API_KEY_IP_ADDRESS_BLOCKED",
        "API_KEY_ANDROID_APP_BLOCKED",
        "API_KEY_IOS_APP_BLOCKED",
        "ACCESS_TOKEN_EXPIRED",
        "CREDENTIALS_INVALID",
    }
)
_AUTH_TEXT_MARKERS = (
    "API_KEY_INVALID",
    "API KEY NOT VALID",
    "INVALID API KEY",
    "API_KEY_EXPIRED",
    "API KEY EXPIRED",
    "API_KEY_SERVICE_BLOCKED",
    "API_KEY_HTTP_REFERRER_BLOCKED",
    "API_KEY_IP_ADDRESS_BLOCKED",
    "API_KEY_ANDROID_APP_BLOCKED",
    "API_KEY_IOS_APP_BLOCKED",
    "API KEY BLOCKED",
    "UNAUTHENTICATED",
    "INVALID_CREDENTIALS",
    "CREDENTIALS_INVALID",
)
_QUOTA_ERROR_REASONS = frozenset(
    {
        "RESOURCE_EXHAUSTED",
        "RATE_LIMIT_EXCEEDED",
        "QUOTA_EXCEEDED",
    }
)
_QUOTA_TEXT_MARKERS = (
    "RESOURCE_EXHAUSTED",
    "QUOTA EXCEEDED",
    "QUOTA_EXCEEDED",
    "RATE_LIMIT_EXCEEDED",
    "TOO MANY REQUESTS",
)
_TRANSIENT_HTTP_CODES = frozenset({500, 502, 503, 504})
_TRANSIENT_STATUSES = frozenset({"UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED"})
_TRANSIENT_TEXT_MARKERS = (
    "503 UNAVAILABLE",
    "502 BAD GATEWAY",
    "500 INTERNAL",
    "504 DEADLINE_EXCEEDED",
    "DEADLINE_EXCEEDED",
    "SERVICE UNAVAILABLE",
    "TIMED OUT",
    "CONNECTION RESET",
    "CONNECTION REFUSED",
)

GEMINI_API_EXCEPTIONS: tuple[type[BaseException], ...] = (
    GoogleGenerativeAIError,
    LangChainException,
    APIError,
    httpx.HTTPError,
    httpx2.HTTPError,
    TimeoutError,
    ConnectionError,
    OSError,
)


class GeminiAPIError(RuntimeError):
    """Raised when a Gemini API or transport request fails."""

    error_code: str = "gemini_error"


class GeminiAuthError(GeminiAPIError):
    """Raised when Google Gemini rejects an API key or credential (400/401/403 auth reasons)."""

    error_code: str = "byok_key_rejected"


class GeminiQuotaError(GeminiAPIError):
    """Raised when Google Gemini reports upstream quota or rate exhaustion (429 / RESOURCE_EXHAUSTED)."""

    error_code: str = "provider_quota_exceeded"


class GeminiAvailabilityError(GeminiAPIError):
    """Raised when Google Gemini or network transport is unavailable (5xx, timeout, connection failure)."""

    error_code: str = "provider_unavailable"


class EmptyLLMResponseError(GeminiAPIError):
    """Raised when the Gemini model returns an empty or whitespace-only answer."""


def extract_secret_values(*candidates: object) -> list[str]:
    """Collect non-empty secret strings from candidate values and environment variables."""
    secrets: list[str] = []
    for candidate in candidates:
        if isinstance(candidate, SecretStr):
            value = candidate.get_secret_value().strip()
        elif isinstance(candidate, str):
            value = candidate.strip()
        else:
            continue
        if value and value not in secrets:
            secrets.append(value)

    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "SUPADATA_API_KEY"):
        env_value = os.getenv(env_name, "").strip()
        if env_value and env_value not in secrets:
            secrets.append(env_value)
    return secrets


def redact_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Remove known API keys and key-like tokens from error messages and logs."""
    redacted = text
    # Sort longest-first so shorter tokens do not leave suffixes behind after partial overlap.
    ordered_secrets = sorted(
        {s for s in secrets if isinstance(s, str) and s},
        key=len,
        reverse=True,
    )
    for secret in ordered_secrets:
        redacted = redacted.replace(secret, "[REDACTED]")
        encoded = quote(secret, safe="")
        if encoded and encoded != secret:
            redacted = redacted.replace(encoded, "[REDACTED]")
    redacted = _KEY_QUERY_PATTERN.sub(r"\1[REDACTED]", redacted)
    redacted = _HEADER_KEY_PATTERN.sub(r"\1[REDACTED]", redacted)
    redacted = _BEARER_PATTERN.sub(r"\1[REDACTED]", redacted)
    redacted = _GOOGLE_API_KEY_PATTERN.sub("[REDACTED]", redacted)
    return redacted


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen and len(seen) < 16:
        seen.add(id(current))
        yield current
        current = current.__cause__ if current.__cause__ is not None else current.__context__


def _extract_error_reasons(node: object) -> set[str]:
    reasons: set[str] = set()
    stack: list[object] = [node]
    visited = 0
    while stack and visited < 64:
        visited += 1
        item = stack.pop()
        if isinstance(item, Mapping):
            reason = item.get("reason")
            if isinstance(reason, str) and reason.strip():
                reasons.add(reason.strip().upper())
            for val in item.values():
                if isinstance(val, (Mapping, list, tuple)):
                    stack.append(val)
        elif isinstance(item, (list, tuple)):
            for sub in item:
                if isinstance(sub, (Mapping, list, tuple)):
                    stack.append(sub)
    return reasons


def _extract_api_error_metadata(
    exc: BaseException,
) -> tuple[tuple[int, ...], frozenset[str], frozenset[str], str]:
    """Aggregate HTTP codes, status strings, ErrorInfo reasons, and messages across all APIError nodes."""
    codes: list[int] = []
    statuses: set[str] = set()
    reasons: set[str] = set()
    messages: list[str] = []
    for item in _iter_exception_chain(exc):
        if isinstance(item, APIError):
            raw_code = getattr(item, "code", None)
            if isinstance(raw_code, int) and raw_code not in codes:
                codes.append(raw_code)
            raw_status = getattr(item, "status", None)
            if isinstance(raw_status, str) and raw_status.strip():
                statuses.add(raw_status.strip().upper())
            details = getattr(item, "details", None)
            reasons.update(_extract_error_reasons(details))
            msg = str(getattr(item, "message", None) or "").strip()
            if msg:
                messages.append(msg)
    return tuple(codes), frozenset(statuses), frozenset(reasons), "\n".join(messages)


def _is_auth_failure(exc: BaseException, redacted_upper: str) -> bool:
    chain = list(_iter_exception_chain(exc))
    if any(isinstance(node, ModelAuthenticationError) for node in chain):
        return True

    codes, statuses, reasons, api_message = _extract_api_error_metadata(exc)
    if reasons & _AUTH_ERROR_REASONS:
        return True
    if 401 in codes or "UNAUTHENTICATED" in statuses:
        return True

    # HTTP 403 / PERMISSION_DENIED / ModelPermissionDeniedError and HTTP 400 require
    # explicit API-key or credential-rejection evidence rather than generic project/billing denial.
    combined_upper = f"{redacted_upper}\n{api_message.upper()}"
    if (
        400 in codes
        or 403 in codes
        or "PERMISSION_DENIED" in statuses
        or any(
            isinstance(
                node,
                (
                    ClientError,
                    ModelInvalidRequestError,
                    ModelPermissionDeniedError,
                    GoogleGenerativeAIError,
                ),
            )
            for node in chain
        )
    ):
        if any(marker in combined_upper for marker in _AUTH_TEXT_MARKERS):
            return True
    return False


def _is_quota_failure(exc: BaseException, redacted_upper: str) -> bool:
    chain = list(_iter_exception_chain(exc))
    if any(isinstance(node, ModelRateLimitError) for node in chain):
        return True

    codes, statuses, reasons, api_message = _extract_api_error_metadata(exc)
    if 429 in codes or "RESOURCE_EXHAUSTED" in statuses or bool(reasons & _QUOTA_ERROR_REASONS):
        return True

    combined_upper = f"{redacted_upper}\n{api_message.upper()}"
    if any(marker in combined_upper for marker in _QUOTA_TEXT_MARKERS):
        return True
    if any(isinstance(node, (ClientError, GoogleGenerativeAIError, LangChainException)) for node in chain):
        if re.search(r"\b429\b", combined_upper):
            return True
    return False


def _is_availability_failure(exc: BaseException, redacted_upper: str) -> bool:
    chain = list(_iter_exception_chain(exc))
    for node in chain:
        if isinstance(
            node,
            (
                ServerError,
                ModelAPIError,
                httpx.HTTPError,
                httpx2.HTTPError,
                TimeoutError,
                ConnectionError,
                OSError,
            ),
        ):
            return True

    codes, statuses, _reasons, api_message = _extract_api_error_metadata(exc)
    if any(c in _TRANSIENT_HTTP_CODES or 500 <= c < 600 for c in codes):
        return True
    if statuses & _TRANSIENT_STATUSES:
        return True

    combined_upper = f"{redacted_upper}\n{api_message.upper()}"
    if any(marker in combined_upper for marker in _TRANSIENT_TEXT_MARKERS):
        return True
    if any(isinstance(node, (GoogleGenerativeAIError, LangChainException)) for node in chain):
        if re.search(r"\b50[0234]\b", combined_upper):
            return True
    return False


def _is_deadline_exceeded_error(exc: BaseException, detail: str) -> bool:
    codes, statuses, _reasons, _api_msg = _extract_api_error_metadata(exc)
    if 504 in codes or "DEADLINE_EXCEEDED" in statuses:
        return True
    upper_detail = detail.upper()
    return "DEADLINE_EXCEEDED" in upper_detail or _STATUS_504_PATTERN.search(detail) is not None


def to_gemini_api_error(
    exc: BaseException,
    operation: str,
    secrets: Sequence[str] = (),
) -> GeminiAPIError:
    """Translate a Gemini SDK/HTTP exception into a classified, secret-redacted GeminiAPIError."""
    all_secrets = list(secrets) + extract_secret_values()
    raw_detail = str(exc).strip()
    detail = redact_secrets(raw_detail, all_secrets)
    redacted_upper = detail.upper()

    if _is_auth_failure(exc, redacted_upper):
        # Never expose raw upstream provider payloads or key details on auth failures.
        result: GeminiAPIError = GeminiAuthError(
            f"Google Gemini rejected the API key during {operation}. "
            "Check or replace your API key and try again."
        )
        result.__cause__ = exc
        return result

    if detail:
        message = f"Gemini {operation} failed: {detail}"
    else:
        message = f"Gemini {operation} failed with {exc.__class__.__name__}."

    if _is_quota_failure(exc, redacted_upper):
        result = GeminiQuotaError(message)
    elif _is_deadline_exceeded_error(exc, detail):
        result = GeminiAvailabilityError(f"{message}\n{_DEADLINE_EXCEEDED_HINT}")
    elif _is_availability_failure(exc, redacted_upper):
        result = GeminiAvailabilityError(message)
    else:
        result = GeminiAPIError(message)
    result.__cause__ = exc
    return result
