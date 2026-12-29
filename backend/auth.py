"""Passphrase access gate, CSPRNG HttpOnly session management, and same-origin CSRF checks."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hmac
import ipaddress
import logging
import os
import re
import secrets
import threading
import time
from typing import Callable, Literal
import unicodedata
from urllib.parse import urlsplit

from fastapi import Request, Response

from backend.execution_credentials import (
    CREDENTIAL_SOURCE_SERVER,
    CREDENTIAL_SOURCE_VISITOR,
    CredentialSource,
    ExecutionAuthModeIncompatibleError,
    ExecutionAuthorization,
    ExecutionCredentialSnapshot,
    ExecutionCredentialUnavailableError,
    ExecutionOwnershipMismatchError,
    ExecutionSessionUnavailableError,
    StaleExecutionAuthorizationError,
)
from backend.rate_limit import is_trusted_proxy_request

_logger = logging.getLogger(__name__)

AUTH_MODE_ENV = "CLIPSENSE_AUTH_MODE"
AUTH_MODE_PUBLIC_DEMO = "public_demo"
AUTH_MODE_PASSPHRASE = "passphrase"
AuthMode = Literal["public_demo", "passphrase"]
AuthKind = Literal["anonymous", "passphrase"]

ACCESS_PASSPHRASE_ENV = "CLIPSENSE_ACCESS_PASSPHRASE"
PUBLIC_ORIGIN_ENV = "CLIPSENSE_PUBLIC_ORIGIN"
SESSION_TTL_ENV = "CLIPSENSE_SESSION_TTL_SECONDS"
DEMO_SESSION_TTL_ENV = "CLIPSENSE_DEMO_SESSION_TTL_SECONDS"
COOKIE_SECURE_ENV = "CLIPSENSE_COOKIE_SECURE"
SESSION_COOKIE_NAME = "clipsense_session"

DEFAULT_SESSION_TTL_SECONDS = 12 * 60 * 60
DEFAULT_DEMO_SESSION_TTL_SECONDS = 60 * 60
MIN_SESSION_TTL_SECONDS = 60
DEFAULT_MAX_SESSIONS = 1000

BYOK_MIN_KEY_CHARS = 20
BYOK_MAX_KEY_CHARS = 256
_BYOK_PLACEHOLDER_VALUES = frozenset(
    {
        "your_gemini_api_key_here",
        "your_api_key_here",
        "your_google_api_key_here",
        "your-gemini-api-key-here",
        "your-api-key-here",
        "replace_with_your_api_key",
        "enter_your_api_key_here",
        "insert_your_api_key_here",
        "gemini_api_key_here",
        "api_key_placeholder",
        "placeholder_api_key",
        "example_api_key_here",
        "sample_gemini_api_key",
        "dummy_gemini_api_key",
        "test_gemini_api_key_here",
        "changeme_api_key_here",
        "your_supadata_api_key",
    }
)


class AuthConfigurationError(RuntimeError):
    """Raised when auth mode or passphrase configuration is missing or invalid."""


class UnauthenticatedError(RuntimeError):
    """Raised when an API call lacks a valid active session."""


class CsrfOriginError(RuntimeError):
    """Raised when a state-changing request fails same-origin validation."""


class ByokAccessForbiddenError(RuntimeError):
    """Raised when BYOK credential management is disallowed for the current mode or session."""


class ByokCredentialValidationError(ValueError):
    """Raised when a submitted BYOK credential fails offline format validation."""


def validate_byok_api_key(api_key: object) -> str:
    """Validate a visitor Gemini API key offline without echoing, trimming, or mutating it."""
    if type(api_key) is not str:
        raise ByokCredentialValidationError("Invalid request payload.")
    if len(api_key) < BYOK_MIN_KEY_CHARS or len(api_key) > BYOK_MAX_KEY_CHARS:
        raise ByokCredentialValidationError("Invalid request payload.")
    for ch in api_key:
        if ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F or unicodedata.category(ch).startswith("C"):
            raise ByokCredentialValidationError("Invalid request payload.")
    if api_key.lower() in _BYOK_PLACEHOLDER_VALUES:
        raise ByokCredentialValidationError("Invalid request payload.")
    return api_key


def resolve_auth_mode(explicit_mode: str | None = None) -> AuthMode:
    """Resolve auth mode cleanly: unset/blank -> public_demo; invalid non-empty fails closed."""
    raw = os.getenv(AUTH_MODE_ENV, "") if explicit_mode is None else explicit_mode
    if not isinstance(raw, str):
        raise AuthConfigurationError(
            f"Invalid {AUTH_MODE_ENV} value: expected '{AUTH_MODE_PUBLIC_DEMO}' or '{AUTH_MODE_PASSPHRASE}'."
        )
    normalized = raw.strip().lower()
    if not normalized or normalized == AUTH_MODE_PUBLIC_DEMO:
        return AUTH_MODE_PUBLIC_DEMO
    if normalized == AUTH_MODE_PASSPHRASE:
        return AUTH_MODE_PASSPHRASE
    raise AuthConfigurationError(
        f"Invalid {AUTH_MODE_ENV} value '{raw.strip()}'. Expected '{AUTH_MODE_PUBLIC_DEMO}' or '{AUTH_MODE_PASSPHRASE}'."
    )


@dataclass(frozen=True)
class AuthenticatedSession:
    """Public session descriptor exposing only opaque owner identity (never the cookie token)."""

    owner_id: str
    created_at: float
    expires_at: float
    auth_kind: AuthKind = "passphrase"

    @property
    def expires_at_iso(self) -> str:
        return datetime.fromtimestamp(self.expires_at, tz=timezone.utc).isoformat()


@dataclass(frozen=True)
class ByokCredentialStatus:
    """Non-secret immutable status snapshot for a session's optional BYOK credential."""

    has_key: bool
    key_version: int
    updated_at: float | None = None

    @property
    def updated_at_iso(self) -> str | None:
        if self.updated_at is None:
            return None
        return datetime.fromtimestamp(self.updated_at, tz=timezone.utc).isoformat()


@dataclass
class _SessionRecord:
    """Internal in-memory session record cleared on server restart, expiry, eviction, or logout."""

    session_id: str = field(repr=False)
    owner_id: str
    created_at: float
    expires_at: float
    auth_kind: AuthKind = "passphrase"
    last_seen_at: float = 0.0
    _byok_api_key: str | None = field(default=None, repr=False)
    _byok_key_version: int = 0
    _byok_updated_at: float | None = None
    _binding_id: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)

    def _clear_byok_credential(self) -> None:
        self._byok_api_key = None

    def _byok_status(self) -> ByokCredentialStatus:
        return ByokCredentialStatus(
            has_key=self._byok_api_key is not None,
            key_version=self._byok_key_version,
            updated_at=self._byok_updated_at,
        )


def resolve_session_ttl_seconds(default: int = DEFAULT_SESSION_TTL_SECONDS) -> int:
    """Read optional passphrase session TTL from environment, clamping invalid or tiny values."""
    raw = os.getenv(SESSION_TTL_ENV, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return max(MIN_SESSION_TTL_SECONDS, parsed)


def resolve_demo_session_ttl_seconds(default: int = DEFAULT_DEMO_SESSION_TTL_SECONDS) -> int:
    """Read optional public-demo anonymous session TTL from environment (default 1 hour)."""
    raw = os.getenv(DEMO_SESSION_TTL_ENV, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    return max(MIN_SESSION_TTL_SECONDS, parsed)


_HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")


def _normalize_validated_hostname(raw_host: str, *, allow_ipv6: bool = True) -> str:
    """Validate and normalize an IPv4, bracketed IPv6, or IDNA DNS hostname."""
    if not raw_host or any(ch.isspace() for ch in raw_host):
        raise AuthConfigurationError("Origin hostname is empty or contains whitespace.")
    if "*" in raw_host or "\\" in raw_host or "@" in raw_host:
        raise AuthConfigurationError("Origin hostname contains disallowed characters.")

    if raw_host.startswith("["):
        if not allow_ipv6 or not raw_host.endswith("]"):
            raise AuthConfigurationError("Malformed IPv6 literal in origin.")
        ipv6_inner = raw_host[1:-1]
        if not ipv6_inner or "%" in ipv6_inner:
            raise AuthConfigurationError("Invalid IPv6 address in origin.")
        try:
            return str(ipaddress.IPv6Address(ipv6_inner))
        except ValueError as exc:
            raise AuthConfigurationError("Malformed IPv6 address in origin.") from exc

    if ":" in raw_host or "[" in raw_host or "]" in raw_host:
        raise AuthConfigurationError("Invalid bracket or port delimiter in origin hostname.")

    try:
        ipv4 = ipaddress.IPv4Address(raw_host)
        return str(ipv4)
    except ValueError:
        pass

    try:
        ascii_host = raw_host.encode("idna").decode("ascii").lower()
    except UnicodeError as exc:
        raise AuthConfigurationError("Invalid internationalized hostname in origin.") from exc

    if not ascii_host or len(ascii_host) > 253:
        raise AuthConfigurationError("Origin hostname exceeds length bounds.")
    labels = ascii_host.split(".")
    if any(not _HOSTNAME_LABEL_RE.fullmatch(label) for label in labels):
        raise AuthConfigurationError("Origin contains invalid hostname labels.")
    return ascii_host


def _split_origin_authority(netloc: str) -> tuple[str, int | None]:
    """Parse strict `host[:port]` authority without userinfo or trailing invalid syntax."""
    if not netloc or "@" in netloc or any(ch.isspace() for ch in netloc):
        raise AuthConfigurationError("Origin authority is missing or invalid.")

    if netloc.startswith("["):
        close_idx = netloc.find("]")
        if close_idx == -1:
            raise AuthConfigurationError("Unclosed IPv6 literal in origin.")
        host_part = netloc[: close_idx + 1]
        remainder = netloc[close_idx + 1 :]
        if remainder == "":
            port: int | None = None
        elif remainder.startswith(":"):
            port_str = remainder[1:]
            if not (port_str.isascii() and port_str.isdigit()):
                raise AuthConfigurationError("Invalid port in IPv6 origin.")
            port = int(port_str)
        else:
            raise AuthConfigurationError("Unexpected trailing characters after IPv6 origin.")
    else:
        colon_count = netloc.count(":")
        if colon_count == 0:
            host_part = netloc
            port = None
        elif colon_count == 1:
            host_part, port_str = netloc.split(":", 1)
            if not (port_str.isascii() and port_str.isdigit()):
                raise AuthConfigurationError("Invalid port in origin.")
            port = int(port_str)
        else:
            raise AuthConfigurationError("Malformed host/port syntax in origin.")

    if port is not None and not (1 <= port <= 65_535):
        raise AuthConfigurationError("Origin port is out of valid range (1..65535).")

    normalized_host = _normalize_validated_hostname(host_part)
    return normalized_host, port


def _format_origin_netloc(host: str, port: int, scheme: str) -> str:
    default_port = 443 if scheme == "https" else 80
    try:
        ip_obj = ipaddress.ip_address(host)
        host_repr = f"[{ip_obj}]" if ip_obj.version == 6 else str(ip_obj)
    except ValueError:
        host_repr = host
    return host_repr if port == default_port else f"{host_repr}:{port}"


def _parse_origin_url(
    raw_url: str,
    *,
    require_https: bool,
    allow_path_and_query: bool,
) -> tuple[str, str, int]:
    """Strictly parse a URL into normalized `(scheme, host, effective_port)`."""
    if not isinstance(raw_url, str) or not raw_url:
        raise AuthConfigurationError("Empty origin URL.")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_url):
        raise AuthConfigurationError("Origin URL contains whitespace or control characters.")
    if "\\" in raw_url:
        raise AuthConfigurationError("Origin URL contains invalid backslash character.")

    try:
        parsed = urlsplit(raw_url)
    except ValueError as exc:
        raise AuthConfigurationError("Malformed origin URL syntax.") from exc
    scheme = parsed.scheme.lower()
    allowed_schemes = {"https"} if require_https else {"http", "https"}
    if scheme not in allowed_schemes:
        raise AuthConfigurationError(f"Unsupported origin scheme '{scheme}'.")
    if parsed.username is not None or parsed.password is not None:
        raise AuthConfigurationError("Origin URL must not include credentials.")
    if not allow_path_and_query:
        if parsed.path not in ("", "/"):
            raise AuthConfigurationError("Origin URL must not include a path.")
        if "?" in raw_url or "#" in raw_url or parsed.query or parsed.fragment:
            raise AuthConfigurationError("Origin URL must not include query or fragment.")

    host, port = _split_origin_authority(parsed.netloc)
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    return scheme, host, effective_port


def resolve_public_origin(
    explicit_origin: str | None = None,
) -> tuple[str, str, int] | None:
    """Resolve and validate optional CLIPSENSE_PUBLIC_ORIGIN into `(https, host, port)`."""
    raw = os.getenv(PUBLIC_ORIGIN_ENV, "") if explicit_origin is None else explicit_origin
    if not isinstance(raw, str):
        raise AuthConfigurationError(f"Invalid {PUBLIC_ORIGIN_ENV} value.")
    if not raw.strip():
        return None
    return _parse_origin_url(raw, require_https=True, allow_path_and_query=False)


def _resolve_request_public_origin(request: Request) -> tuple[str, str, int] | None:
    """Resolve canonical public origin from the app's session_store when available, else env."""
    scope = getattr(request, "scope", None)
    app = scope.get("app") if isinstance(scope, dict) else getattr(request, "app", None)
    store = getattr(getattr(app, "state", None), "session_store", None)
    if isinstance(store, InMemorySessionStore):
        return store.public_origin
    return resolve_public_origin()


def should_use_secure_cookie(request: Request) -> bool:
    """Determine cookie Secure flag: explicit override > canonical HTTPS origin > trusted proxy / native HTTPS."""
    raw = os.getenv(COOKIE_SECURE_ENV, "auto").strip().lower()
    if raw in {"1", "true", "yes"}:
        return True
    if raw in {"0", "false", "no"}:
        return False
    if _resolve_request_public_origin(request) is not None:
        return True
    if is_trusted_proxy_request(request):
        forwarded_proto = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        if forwarded_proto == "https":
            return True
    return request.url.scheme.lower() == "https"


def _effective_request_origin(request: Request) -> tuple[str, str]:
    canonical = _resolve_request_public_origin(request)
    if canonical is not None:
        scheme, host, port = canonical
        return scheme, _format_origin_netloc(host, port, scheme)

    trusted = is_trusted_proxy_request(request)
    forwarded_proto = (
        (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        if trusted
        else ""
    )
    scheme = forwarded_proto if forwarded_proto in {"http", "https"} else request.url.scheme.lower()
    forwarded_host = (
        (request.headers.get("x-forwarded-host") or "").split(",")[0].strip().lower()
        if trusted
        else ""
    )
    host = forwarded_host or (request.headers.get("host") or "").strip().lower() or request.url.netloc.lower()
    return scheme, host


def verify_same_origin(request: Request) -> None:
    """Reject cross-site state-changing requests via Sec-Fetch-Site, Origin, and Referer checks."""
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site and sec_fetch_site not in {"same-origin", "none"}:
        raise CsrfOriginError("Cross-origin state-changing request rejected.")

    canonical = _resolve_request_public_origin(request)
    if canonical is not None:
        expected_tuple = canonical
        require_https = True
    else:
        expected_scheme, expected_host = _effective_request_origin(request)
        if not expected_host:
            raise CsrfOriginError("Missing host metadata for origin validation.")
        try:
            expected_tuple = _parse_origin_url(
                f"{expected_scheme}://{expected_host}",
                require_https=False,
                allow_path_and_query=False,
            )
        except AuthConfigurationError as exc:
            raise CsrfOriginError("Invalid request origin metadata.") from exc
        require_https = False

    origin = request.headers.get("origin")
    if origin is not None:
        cleaned_origin = origin.strip()
        if not cleaned_origin or cleaned_origin.lower() == "null":
            raise CsrfOriginError("Null or empty Origin rejected.")
        try:
            origin_tuple = _parse_origin_url(
                cleaned_origin,
                require_https=require_https,
                allow_path_and_query=False,
            )
        except AuthConfigurationError as exc:
            raise CsrfOriginError("Malformed or disallowed Origin header rejected.") from exc
        if origin_tuple != expected_tuple:
            raise CsrfOriginError("Cross-origin request Origin mismatch rejected.")
        return

    referer = request.headers.get("referer")
    if referer is not None:
        cleaned_referer = referer.strip()
        if not cleaned_referer:
            raise CsrfOriginError("Empty Referer rejected.")
        try:
            ref_tuple = _parse_origin_url(
                cleaned_referer,
                require_https=require_https,
                allow_path_and_query=True,
            )
        except AuthConfigurationError as exc:
            raise CsrfOriginError("Malformed or disallowed Referer header rejected.") from exc
        if ref_tuple != expected_tuple:
            raise CsrfOriginError("Cross-origin request Referer mismatch rejected.")
        return

    if canonical is not None:
        raise CsrfOriginError(
            "Origin or Referer header is required when canonical public origin is configured."
        )


class InMemorySessionStore:
    """Process-local CSPRNG session registry cleared on server restart.

    Note: Because ClipSense runs as a single Uvicorn process with process-local job state,
    sessions live strictly in memory. Any server restart invalidates all active sessions
    and requires users to re-authenticate cleanly.
    """

    def __init__(
        self,
        *,
        auth_mode: AuthMode | str | None = None,
        public_origin: str | None = None,
        passphrase: str | None = None,
        ttl_seconds: int | None = None,
        demo_ttl_seconds: int | None = None,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._explicit_auth_mode: AuthMode | None = (
            resolve_auth_mode(auth_mode) if auth_mode is not None else None
        )
        if self._explicit_auth_mode is None:
            # Fail fast if process environment specifies an unrecognized auth mode at startup.
            resolve_auth_mode()
        self._explicit_public_origin: tuple[str, str, int] | None = (
            resolve_public_origin(public_origin) if public_origin is not None else None
        )
        if self._explicit_public_origin is None:
            # Fail fast if process environment specifies an invalid CLIPSENSE_PUBLIC_ORIGIN at startup.
            resolve_public_origin()
        self._explicit_passphrase = passphrase
        self._explicit_ttl_seconds = ttl_seconds
        self._explicit_demo_ttl_seconds = demo_ttl_seconds
        self._max_sessions = max(1, max_sessions)
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, _SessionRecord] = {}
        # Private O(1) index mapping non-bearer _binding_id -> session_id (never credentials).
        self._sessions_by_binding: dict[str, str] = {}
        # Authoritative post-unlock removal listeners (e.g. QuotaAccountingEngine.remove_session).
        self._owner_removed_listeners: list[Callable[[str], None]] = []

    def add_owner_removed_listener(self, callback: Callable[[str], None]) -> None:
        """Register a listener invoked with removed owner_id strictly after releasing _lock."""
        if not callable(callback):
            raise TypeError("owner-removed listener must be callable.")
        with self._lock:
            if callback not in self._owner_removed_listeners:
                self._owner_removed_listeners.append(callback)

    def remove_owner_removed_listener(self, callback: Callable[[str], None]) -> None:
        """Unregister a previously attached owner-removed listener."""
        with self._lock:
            try:
                self._owner_removed_listeners.remove(callback)
            except ValueError:
                pass

    def _notify_owners_removed(self, removed_owners: list[str]) -> None:
        """Invoke owner-removed listeners strictly outside self._lock to prevent lock nesting."""
        if not removed_owners:
            return
        with self._lock:
            listeners = tuple(self._owner_removed_listeners)
        if not listeners:
            return
        for owner_id in removed_owners:
            if not owner_id:
                continue
            for listener in listeners:
                try:
                    listener(owner_id)
                except Exception:
                    _logger.warning("Session owner-removed listener raised an error.")

    @property
    def auth_mode(self) -> AuthMode:
        if self._explicit_auth_mode is not None:
            return self._explicit_auth_mode
        return resolve_auth_mode()

    @property
    def public_origin(self) -> tuple[str, str, int] | None:
        if self._explicit_public_origin is not None:
            return self._explicit_public_origin
        return resolve_public_origin()

    def _configured_passphrase(self) -> str | None:
        raw = (
            self._explicit_passphrase
            if self._explicit_passphrase is not None
            else os.getenv(ACCESS_PASSPHRASE_ENV, "")
        )
        if not isinstance(raw, str) or not raw.strip():
            return None
        return raw

    @property
    def ttl_seconds(self) -> int:
        if self._explicit_ttl_seconds is not None:
            return max(MIN_SESSION_TTL_SECONDS, self._explicit_ttl_seconds)
        return resolve_session_ttl_seconds()

    @property
    def demo_ttl_seconds(self) -> int:
        if self._explicit_demo_ttl_seconds is not None:
            return max(MIN_SESSION_TTL_SECONDS, self._explicit_demo_ttl_seconds)
        if self._explicit_ttl_seconds is not None:
            return max(MIN_SESSION_TTL_SECONDS, self._explicit_ttl_seconds)
        return resolve_demo_session_ttl_seconds()

    @property
    def is_configured(self) -> bool:
        mode = self.auth_mode
        if mode == AUTH_MODE_PUBLIC_DEMO:
            return True
        return self._configured_passphrase() is not None

    def verify_passphrase(self, candidate: str) -> bool:
        """Verify passphrase using constant-time digest comparison; fail closed if unconfigured."""
        if self.auth_mode != AUTH_MODE_PASSPHRASE:
            raise AuthConfigurationError(
                "Passphrase authentication is disabled in public demo mode."
            )
        configured = self._configured_passphrase()
        if configured is None:
            raise AuthConfigurationError(
                "Access passphrase is not configured on the server."
            )
        if not isinstance(candidate, str) or not candidate:
            return False
        return hmac.compare_digest(candidate.encode("utf-8"), configured.encode("utf-8"))

    def _evict_for_capacity_locked(
        self,
        now: float,
        *,
        active_owner_ids: AbstractSet[str] = frozenset(),
        owned_owner_ids: AbstractSet[str] = frozenset(),
        removed_owners: list[str] | None = None,
    ) -> None:
        self._prune_expired_locked(now, removed_owners=removed_owners)
        while len(self._sessions) >= self._max_sessions:
            victim_sid: str | None = None
            victim_priority: tuple[int, float] | None = None
            for sid, rec in self._sessions.items():
                has_active_job = rec.owner_id in active_owner_ids
                has_any_job = has_active_job or (rec.owner_id in owned_owner_ids)
                if rec.auth_kind == "anonymous":
                    if not has_any_job:
                        tier = 0
                    elif not has_active_job:
                        tier = 1
                    else:
                        tier = 3
                else:
                    if not has_any_job:
                        tier = 2
                    elif not has_active_job:
                        tier = 3
                    else:
                        tier = 4
                last_used = rec.last_seen_at if rec.last_seen_at > 0.0 else rec.created_at
                score = (tier, last_used)
                if victim_priority is None or score < victim_priority:
                    victim_priority = score
                    victim_sid = sid
            if victim_sid is None:
                break
            self._remove_record_locked(victim_sid, removed_owners=removed_owners)

    def create_session(
        self,
        *,
        active_owner_ids: AbstractSet[str] = frozenset(),
        owned_owner_ids: AbstractSet[str] = frozenset(),
    ) -> tuple[str, AuthenticatedSession]:
        """Issue a fresh CSPRNG passphrase session cookie token and decoupled opaque owner_id."""
        if self.auth_mode != AUTH_MODE_PASSPHRASE or not self.is_configured:
            raise AuthConfigurationError(
                "Access passphrase is not configured on the server."
            )
        now = self._clock()
        ttl = self.ttl_seconds
        session_id = secrets.token_urlsafe(32)
        owner_id = secrets.token_hex(16)
        expires_at = now + ttl
        record = _SessionRecord(
            session_id=session_id,
            owner_id=owner_id,
            created_at=now,
            expires_at=expires_at,
            auth_kind="passphrase",
            last_seen_at=now,
        )
        removed_owners: list[str] = []
        with self._lock:
            self._evict_for_capacity_locked(
                now,
                active_owner_ids=active_owner_ids,
                owned_owner_ids=owned_owner_ids,
                removed_owners=removed_owners,
            )
            self._register_record_locked(record)
        self._notify_owners_removed(removed_owners)
        return session_id, AuthenticatedSession(
            owner_id=owner_id,
            created_at=now,
            expires_at=expires_at,
            auth_kind="passphrase",
        )

    def create_anonymous_session(
        self,
        *,
        active_owner_ids: AbstractSet[str] = frozenset(),
        owned_owner_ids: AbstractSet[str] = frozenset(),
    ) -> tuple[str, AuthenticatedSession]:
        """Issue a fixed-lifetime anonymous visitor session in public_demo mode."""
        if self.auth_mode != AUTH_MODE_PUBLIC_DEMO:
            raise AuthConfigurationError(
                "Anonymous demo sessions are disabled when passphrase mode is active."
            )
        now = self._clock()
        ttl = self.demo_ttl_seconds
        session_id = secrets.token_urlsafe(32)
        owner_id = secrets.token_hex(16)
        expires_at = now + ttl
        record = _SessionRecord(
            session_id=session_id,
            owner_id=owner_id,
            created_at=now,
            expires_at=expires_at,
            auth_kind="anonymous",
            last_seen_at=now,
        )
        removed_owners: list[str] = []
        with self._lock:
            self._evict_for_capacity_locked(
                now,
                active_owner_ids=active_owner_ids,
                owned_owner_ids=owned_owner_ids,
                removed_owners=removed_owners,
            )
            self._register_record_locked(record)
        self._notify_owners_removed(removed_owners)
        return session_id, AuthenticatedSession(
            owner_id=owner_id,
            created_at=now,
            expires_at=expires_at,
            auth_kind="anonymous",
        )

    def rotate_session(self, session_id: str | None) -> tuple[str, AuthenticatedSession] | None:
        """Issue a new CSPRNG session token preserving owner_id/expiry without copying BYOK credentials."""
        if not isinstance(session_id, str) or not session_id:
            return None
        mode = self.auth_mode
        if mode == AUTH_MODE_PASSPHRASE and not self.is_configured:
            return None
        removed_owners: list[str] = []
        result: tuple[str, AuthenticatedSession] | None = None
        with self._lock:
            now = self._clock()
            record = self._sessions.get(session_id)
            if record is None:
                return None
            if now >= record.expires_at:
                self._remove_record_locked(session_id, removed_owners=removed_owners)
            elif mode == AUTH_MODE_PASSPHRASE and record.auth_kind == "anonymous":
                self._remove_record_locked(session_id, removed_owners=removed_owners)
            else:
                had_byok_key = record._byok_api_key is not None
                next_byok_version = (
                    record._byok_key_version + 1 if had_byok_key else record._byok_key_version
                )
                next_byok_updated_at = now if had_byok_key else record._byok_updated_at
                # Token rotation preserves owner_id: intentionally do NOT notify owner-removed listeners.
                self._remove_record_locked(session_id)
                new_session_id = secrets.token_urlsafe(32)
                rotated = _SessionRecord(
                    session_id=new_session_id,
                    owner_id=record.owner_id,
                    created_at=record.created_at,
                    expires_at=record.expires_at,
                    auth_kind=record.auth_kind,
                    last_seen_at=now,
                    _byok_api_key=None,
                    _byok_key_version=next_byok_version,
                    _byok_updated_at=next_byok_updated_at,
                )
                self._register_record_locked(rotated)
                result = (
                    new_session_id,
                    AuthenticatedSession(
                        owner_id=rotated.owner_id,
                        created_at=rotated.created_at,
                        expires_at=rotated.expires_at,
                        auth_kind=rotated.auth_kind,
                    ),
                )
        self._notify_owners_removed(removed_owners)
        return result

    def _require_byok_record_locked(
        self,
        session_id: str | None,
        *,
        mode: AuthMode,
        now: float,
        removed_owners: list[str] | None = None,
    ) -> _SessionRecord:
        if mode != AUTH_MODE_PUBLIC_DEMO:
            if isinstance(session_id, str) and session_id:
                existing = self._sessions.get(session_id)
                if existing is not None and existing.auth_kind == "anonymous":
                    self._remove_record_locked(session_id, removed_owners=removed_owners)
            raise ByokAccessForbiddenError(
                "BYOK credential management is disabled when passphrase mode is active."
            )
        if not isinstance(session_id, str) or not session_id:
            raise UnauthenticatedError("Authentication required.")
        record = self._sessions.get(session_id)
        if record is None:
            raise UnauthenticatedError("Authentication required.")
        if now >= record.expires_at:
            self._remove_record_locked(session_id, removed_owners=removed_owners)
            raise UnauthenticatedError("Authentication required.")
        if record.auth_kind != "anonymous":
            raise ByokAccessForbiddenError(
                "BYOK credential management is only available for anonymous public demo sessions."
            )
        return record

    def get_byok_status(self, session_id: str | None) -> ByokCredentialStatus:
        """Atomically return non-secret BYOK credential status without mutating session state."""
        mode = self.auth_mode
        removed_owners: list[str] = []
        try:
            with self._lock:
                now = self._clock()
                record = self._require_byok_record_locked(
                    session_id, mode=mode, now=now, removed_owners=removed_owners
                )
                return record._byok_status()
        finally:
            self._notify_owners_removed(removed_owners)

    def set_byok_credential(
        self,
        session_id: str | None,
        api_key: str,
    ) -> ByokCredentialStatus:
        """Validate offline, then atomically attach or replace a session-scoped BYOK credential."""
        validated_key = validate_byok_api_key(api_key)
        mode = self.auth_mode
        removed_owners: list[str] = []
        try:
            with self._lock:
                now = self._clock()
                record = self._require_byok_record_locked(
                    session_id, mode=mode, now=now, removed_owners=removed_owners
                )
                record._byok_api_key = validated_key
                record._byok_key_version += 1
                record._byok_updated_at = now
                return record._byok_status()
        finally:
            self._notify_owners_removed(removed_owners)

    def clear_byok_credential(self, session_id: str | None) -> ByokCredentialStatus:
        """Atomically clear a session-scoped BYOK credential (idempotent no-op when already empty)."""
        mode = self.auth_mode
        removed_owners: list[str] = []
        try:
            with self._lock:
                now = self._clock()
                record = self._require_byok_record_locked(
                    session_id, mode=mode, now=now, removed_owners=removed_owners
                )
                if record._byok_api_key is not None:
                    record._clear_byok_credential()
                    record._byok_key_version += 1
                    record._byok_updated_at = now
                return record._byok_status()
        finally:
            self._notify_owners_removed(removed_owners)

    def _select_credential_source_locked(
        self,
        *,
        session_id: str,
        record: _SessionRecord,
        mode: AuthMode,
        removed_owners: list[str] | None = None,
    ) -> CredentialSource:
        if record.auth_kind == "anonymous":
            if mode != AUTH_MODE_PUBLIC_DEMO:
                self._remove_record_locked(session_id, removed_owners=removed_owners)
                raise ExecutionAuthModeIncompatibleError(
                    "Authentication mode is incompatible with this session."
                )
            if record._byok_api_key is None:
                return CREDENTIAL_SOURCE_SERVER
            if type(record._byok_api_key) is str and record._byok_api_key:
                return CREDENTIAL_SOURCE_VISITOR
            raise ExecutionCredentialUnavailableError("Credential state is unavailable.")
        if record.auth_kind == "passphrase":
            if record._byok_api_key is not None:
                raise ExecutionAuthModeIncompatibleError(
                    "Authentication mode is incompatible with visitor credentials."
                )
            return CREDENTIAL_SOURCE_SERVER
        raise ExecutionAuthModeIncompatibleError(
            "Authentication mode is incompatible with this session."
        )

    def capture_execution_authorization(
        self,
        session_id: str | None,
    ) -> ExecutionAuthorization:
        """Atomically capture a non-secret execution authorization without mutating session state.

        Linearization point: entry/exit of ``self._lock``. Never refreshes TTL or
        ``last_seen_at``, never alters key version/timestamps, never loads ``.env``,
        and never constructs provider clients.
        """
        mode = self.auth_mode
        passphrase_configured = (
            self._configured_passphrase() is not None
            if mode == AUTH_MODE_PASSPHRASE
            else True
        )
        removed_owners: list[str] = []
        try:
            with self._lock:
                now = self._clock()
                if mode == AUTH_MODE_PASSPHRASE and not passphrase_configured:
                    raise ExecutionAuthModeIncompatibleError(
                        "Authentication mode is incompatible or unavailable."
                    )
                if not isinstance(session_id, str) or not session_id:
                    raise ExecutionSessionUnavailableError("Session is no longer active.")
                record = self._sessions.get(session_id)
                if record is None:
                    raise ExecutionSessionUnavailableError("Session is no longer active.")
                if now >= record.expires_at:
                    self._remove_record_locked(session_id, removed_owners=removed_owners)
                    raise ExecutionSessionUnavailableError("Session is no longer active.")
                credential_source = self._select_credential_source_locked(
                    session_id=session_id,
                    record=record,
                    mode=mode,
                    removed_owners=removed_owners,
                )
                if (
                    type(record._binding_id) is not str
                    or not record._binding_id
                    or self._sessions_by_binding.get(record._binding_id) != session_id
                ):
                    raise ExecutionCredentialUnavailableError("Credential state is unavailable.")
                if type(record._byok_key_version) is not int or record._byok_key_version < 0:
                    raise ExecutionCredentialUnavailableError("Credential state is unavailable.")
                return ExecutionAuthorization(
                    owner_id=record.owner_id,
                    auth_kind=record.auth_kind,
                    credential_source=credential_source,
                    key_version=record._byok_key_version,
                    _session_binding=record._binding_id,
                )
        finally:
            self._notify_owners_removed(removed_owners)

    def resolve_execution_credentials(
        self,
        authorization: ExecutionAuthorization,
    ) -> ExecutionCredentialSnapshot:
        """Revalidate an execution authorization and return a short-lived credential snapshot.

        Linearization point: entry/exit of ``self._lock``. Future Task 3B/3C callers
        must invoke this immediately before each distinct provider dispatch without
        retaining the returned snapshot in queues, registries, or session DTOs.
        Never mutates ``last_seen_at`` or extends session expiry.
        """
        if not isinstance(authorization, ExecutionAuthorization):
            raise ExecutionOwnershipMismatchError("Execution authorization is invalid.")
        mode = self.auth_mode
        passphrase_configured = (
            self._configured_passphrase() is not None
            if mode == AUTH_MODE_PASSPHRASE
            else True
        )
        removed_owners: list[str] = []
        try:
            with self._lock:
                now = self._clock()
                if mode == AUTH_MODE_PASSPHRASE and not passphrase_configured:
                    raise ExecutionAuthModeIncompatibleError(
                        "Authentication mode is incompatible or unavailable."
                    )
                binding = authorization._session_binding
                session_id = self._sessions_by_binding.get(binding)
                if session_id is None:
                    raise ExecutionSessionUnavailableError("Session is no longer active.")
                record = self._sessions.get(session_id)
                if record is None:
                    self._sessions_by_binding.pop(binding, None)
                    raise ExecutionSessionUnavailableError("Session is no longer active.")
                if (
                    type(record._binding_id) is not str
                    or not record._binding_id
                    or not hmac.compare_digest(record._binding_id, binding)
                ):
                    self._sessions_by_binding.pop(binding, None)
                    raise ExecutionSessionUnavailableError("Session is no longer active.")
                if now >= record.expires_at:
                    self._remove_record_locked(session_id, removed_owners=removed_owners)
                    raise ExecutionSessionUnavailableError("Session is no longer active.")
                if not hmac.compare_digest(record.owner_id, authorization.owner_id):
                    raise ExecutionOwnershipMismatchError(
                        "Execution authorization does not match the active session."
                    )
                if record.auth_kind != authorization.auth_kind:
                    raise ExecutionOwnershipMismatchError(
                        "Execution authorization does not match the active session."
                    )
                current_source = self._select_credential_source_locked(
                    session_id=session_id,
                    record=record,
                    mode=mode,
                    removed_owners=removed_owners,
                )
                if (
                    record.auth_kind == "passphrase"
                    and authorization.credential_source != CREDENTIAL_SOURCE_SERVER
                ):
                    raise ExecutionAuthModeIncompatibleError(
                        "Authentication mode is incompatible with visitor credentials."
                    )
                if type(record._byok_key_version) is not int or record._byok_key_version < 0:
                    raise ExecutionCredentialUnavailableError("Credential state is unavailable.")
                if (
                    current_source != authorization.credential_source
                    or record._byok_key_version != authorization.key_version
                ):
                    raise StaleExecutionAuthorizationError(
                        "Execution authorization is stale due to credential state change."
                    )
                if current_source == CREDENTIAL_SOURCE_VISITOR:
                    return ExecutionCredentialSnapshot.for_visitor(
                        record._byok_api_key,  # type: ignore[arg-type]
                        key_version=record._byok_key_version,
                    )
                return ExecutionCredentialSnapshot.for_server(
                    key_version=record._byok_key_version,
                )
        finally:
            self._notify_owners_removed(removed_owners)

    def get_session(self, session_id: str | None) -> AuthenticatedSession | None:
        """Validate a session token and prune it automatically on expiry without extending TTL."""
        mode = self.auth_mode
        if mode == AUTH_MODE_PASSPHRASE and not self.is_configured:
            return None
        if not isinstance(session_id, str) or not session_id:
            return None
        removed_owners: list[str] = []
        session_out: AuthenticatedSession | None = None
        with self._lock:
            now = self._clock()
            record = self._sessions.get(session_id)
            if record is not None:
                if now >= record.expires_at:
                    self._remove_record_locked(session_id, removed_owners=removed_owners)
                elif mode == AUTH_MODE_PASSPHRASE and record.auth_kind != "passphrase":
                    self._remove_record_locked(session_id, removed_owners=removed_owners)
                else:
                    record.last_seen_at = now
                    session_out = AuthenticatedSession(
                        owner_id=record.owner_id,
                        created_at=record.created_at,
                        expires_at=record.expires_at,
                        auth_kind=record.auth_kind,
                    )
        self._notify_owners_removed(removed_owners)
        return session_out

    def invalidate_session(self, session_id: str | None) -> bool:
        """Invalidate a session token on logout and drop any stored credential reference."""
        if not isinstance(session_id, str) or not session_id:
            return False
        removed_owners: list[str] = []
        with self._lock:
            removed = self._remove_record_locked(session_id, removed_owners=removed_owners)
        self._notify_owners_removed(removed_owners)
        return removed

    def active_owner_ids(self) -> frozenset[str]:
        """Return a read-only snapshot of active logical owner IDs after pruning expired sessions."""
        removed_owners: list[str] = []
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now, removed_owners=removed_owners)
            owners = frozenset(rec.owner_id for rec in self._sessions.values())
        self._notify_owners_removed(removed_owners)
        return owners

    def active_session_count(self) -> int:
        removed_owners: list[str] = []
        with self._lock:
            now = self._clock()
            self._prune_expired_locked(now, removed_owners=removed_owners)
            count = len(self._sessions)
        self._notify_owners_removed(removed_owners)
        return count

    def prune_expired(self) -> int:
        """Remove all expired session records and clear their credential references."""
        removed_owners: list[str] = []
        with self._lock:
            now = self._clock()
            count = self._prune_expired_locked(now, removed_owners=removed_owners)
        self._notify_owners_removed(removed_owners)
        return count

    def clear_all(self) -> None:
        removed_owners: list[str] = []
        with self._lock:
            for record in self._sessions.values():
                if record.owner_id:
                    removed_owners.append(record.owner_id)
                record._clear_byok_credential()
                record._binding_id = ""
            self._sessions.clear()
            self._sessions_by_binding.clear()
        self._notify_owners_removed(removed_owners)

    def _register_record_locked(self, record: _SessionRecord) -> None:
        self._sessions[record.session_id] = record
        self._sessions_by_binding[record._binding_id] = record.session_id

    def _remove_record_locked(
        self,
        session_id: str,
        *,
        removed_owners: list[str] | None = None,
    ) -> bool:
        record = self._sessions.pop(session_id, None)
        if record is None:
            return False
        if removed_owners is not None and record.owner_id:
            removed_owners.append(record.owner_id)
        binding_id = record._binding_id
        if binding_id and self._sessions_by_binding.get(binding_id) == session_id:
            self._sessions_by_binding.pop(binding_id, None)
        record._clear_byok_credential()
        record._binding_id = ""
        return True

    def _prune_expired_locked(
        self,
        now: float,
        *,
        removed_owners: list[str] | None = None,
    ) -> int:
        expired = [sid for sid, rec in self._sessions.items() if now >= rec.expires_at]
        for sid in expired:
            self._remove_record_locked(sid, removed_owners=removed_owners)
        return len(expired)


def set_session_cookie(
    response: Response,
    request: Request,
    session_id: str,
    *,
    max_age: int,
) -> None:
    """Attach the HttpOnly SameSite session cookie to a login response."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_id,
        max_age=max_age,
        path="/",
        httponly=True,
        samesite="lax",
        secure=should_use_secure_cookie(request),
    )


def clear_session_cookie(response: Response, request: Request) -> None:
    """Expire and remove the HttpOnly session cookie cleanly on logout."""
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        samesite="lax",
        secure=should_use_secure_cookie(request),
    )
