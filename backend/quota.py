"""Process-local atomic quota accounting engine and reservation infrastructure.

Scope:
Task 4A provides standalone, provider-free, in-memory quota accounting primitives
for later route/job integration (Task 4B for Gemini operations, Task 4C for Supadata
transcript fallback). This module does NOT wire into FastAPI routes, video jobs,
provider SDKs, or application startup.

Authoritative quota policy defaults:
- Tier A (anonymous + server-managed Gemini only; per logical session, no rolling reset):
    - 1 logical video ingestion
    - 5 logical conversational questions (shared across JSON and SSE)
  Bypassed by anonymous visitor-key (BYOK) and passphrase-authenticated sessions.
- Tier B (shared across all valid auth kinds and credential sources; rolling 86,400s per IP):
    - 2 logical video ingestions
    - 10 logical conversational questions (shared across JSON and SSE)
- Tier C (Supadata fallback; always server-managed, independent of Gemini accounting):
    - 5 calls per logical session (no rolling reset)
    - 5 calls per trusted client IP per rolling 86,400s
    - 5 calls globally per rolling 86,400s
- No global Gemini budget is defined.

Reservation state machine:
- ``RESERVED`` -> ``COMMITTED``: via ``commit()`` on an active unexpired handle.
  Transitions reserved capacity to committed consumption exactly once. Rolling-window
  expiration is measured from the commit timestamp.
- ``RESERVED`` -> ``RELEASED``: via ``release()`` before dispatch, via TTL expiration
  during maintenance, or via ``remove_session()`` / ``prune_inactive_sessions()``.
  Restores reserved capacity without touching committed usage.
- ``COMMITTED`` is terminal: duplicate ``commit()`` never double-charges and
  ``release()`` after commit never refunds usage.
- ``RELEASED`` is terminal: duplicate ``release()`` never creates extra capacity and
  ``commit()`` after release/expiration/invalidation never reactivates the reservation.

Idempotency without unbounded terminal registries:
The engine stores ONLY currently active (``RESERVED``) entries in a bounded
``OrderedDict``. Once a reservation transitions out of ``RESERVED`` it is removed
immediately from the engine. Engine-bound, non-copyable, externally immutable
``QuotaReservation`` handles record their terminal transition locally so duplicate
calls return exact status without retaining unbounded server-side history.
Because callers cannot mutate engine buckets without a matching active record,
tampered, forged, expired, or foreign handles can never affect accounting or
authorize dispatch.

Locking & lifecycle note:
All engine mutations and inspections synchronize on a single non-reentrant
``threading.Lock`` held strictly in-memory with zero I/O, awaits, or external
callbacks (other than the injected monotonic clock). No background threads or
polling loops are created.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Set as AbstractSet
from dataclasses import dataclass, field
from enum import Enum
import hmac
import ipaddress
import math
import secrets
import threading
import time
from typing import Literal, NoReturn

from backend.execution_credentials import (
    AuthKindLiteral,
    CREDENTIAL_SOURCE_SERVER,
    CREDENTIAL_SOURCE_VISITOR,
    CredentialSource,
    ExecutionAuthorization,
)

DEFAULT_ROLLING_WINDOW_SECONDS = 86_400.0
DEFAULT_SESSION_INGEST_LIMIT = 1
DEFAULT_SESSION_QUESTION_LIMIT = 5
DEFAULT_IP_INGEST_LIMIT = 2
DEFAULT_IP_QUESTION_LIMIT = 10
DEFAULT_SUPADATA_SESSION_LIMIT = 5
DEFAULT_SUPADATA_IP_LIMIT = 5
DEFAULT_SUPADATA_GLOBAL_LIMIT = 5

# Default pre-dispatch reservation lifetime (5 minutes):
# Exceeds worst-case pre-dispatch wait (queued ingestion behind 2 active jobs +
# Supadata 5s connect / 15s read / 1.05s pacing + client init), while deterministically
# reclaiming abandoned reservations without relying on GC or background polling.
# Active post-dispatch operations are already COMMITTED and removed from this table,
# so long Gemini calls (REQUEST_TIMEOUT=60s) or SSE streams cannot be expired out.
DEFAULT_RESERVATION_TTL_SECONDS = 300.0

# Bounded capacity defaults sized for a single-worker 512 MiB Render Free instance:
# - Session cap matches InMemorySessionStore DEFAULT_MAX_SESSIONS (1,000).
# - IP cap matches SlidingWindowRateLimiter DEFAULT_RATE_LIMIT_MAX_BUCKETS (2,000).
# - Active reservation cap (256) comfortably exceeds max concurrent ops (6 ingest + 8 chat).
DEFAULT_MAX_SESSION_BUCKETS = 1_000
DEFAULT_MAX_IP_BUCKETS = 2_000
DEFAULT_MAX_ACTIVE_RESERVATIONS = 256

UNKNOWN_CLIENT_IP = "unknown"
_MAX_OWNER_ID_CHARS = 128
_MAX_CLIENT_IP_CHARS = 128
_MAX_RESERVATION_ID_ATTEMPTS = 8

_ALLOWED_AUTH_CREDENTIAL_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("anonymous", CREDENTIAL_SOURCE_SERVER),
        ("anonymous", CREDENTIAL_SOURCE_VISITOR),
        ("passphrase", CREDENTIAL_SOURCE_SERVER),
    }
)

_RESERVATION_INTERNAL_TOKEN = object()


class QuotaOperation(str, Enum):
    """Logical metered operation categories."""

    GEMINI_INGEST = "gemini_ingest"
    GEMINI_QUESTION = "gemini_question"
    SUPADATA_FALLBACK = "supadata_fallback"


class QuotaDimension(str, Enum):
    """Independently enforced quota accounting dimensions."""

    SESSION_INGEST = "session_ingest"
    SESSION_QUESTION = "session_question"
    IP_INGEST = "ip_ingest"
    IP_QUESTION = "ip_question"
    SUPADATA_SESSION = "supadata_session"
    SUPADATA_IP = "supadata_ip"
    SUPADATA_GLOBAL = "supadata_global"


class QuotaRejectionReason(str, Enum):
    """Safe non-secret rejection codes distinguishing quota vs capacity exhaustion."""

    SESSION_INGEST_EXHAUSTED = "session_ingest_exhausted"
    SESSION_QUESTION_EXHAUSTED = "session_question_exhausted"
    IP_INGEST_EXHAUSTED = "ip_ingest_exhausted"
    IP_QUESTION_EXHAUSTED = "ip_question_exhausted"
    SUPADATA_SESSION_EXHAUSTED = "supadata_session_exhausted"
    SUPADATA_IP_EXHAUSTED = "supadata_ip_exhausted"
    SUPADATA_GLOBAL_EXHAUSTED = "supadata_global_exhausted"
    CAPACITY_EXHAUSTED = "quota_capacity_exhausted"


class ReservationState(str, Enum):
    """Lifecycle states of a quota reservation."""

    RESERVED = "reserved"
    COMMITTED = "committed"
    RELEASED = "released"


ResetPolicy = Literal["session", "rolling_window"]
DimensionScope = Literal["session", "ip", "global"]
CommitStatus = Literal[
    "committed",
    "already_committed",
    "already_released",
    "expired",
    "invalid",
    "foreign",
]
ReleaseStatus = Literal[
    "released",
    "already_released",
    "already_committed",
    "expired",
    "invalid",
    "foreign",
]

_DIMENSION_EXHAUSTED_REASON: dict[QuotaDimension, QuotaRejectionReason] = {
    QuotaDimension.SESSION_INGEST: QuotaRejectionReason.SESSION_INGEST_EXHAUSTED,
    QuotaDimension.SESSION_QUESTION: QuotaRejectionReason.SESSION_QUESTION_EXHAUSTED,
    QuotaDimension.IP_INGEST: QuotaRejectionReason.IP_INGEST_EXHAUSTED,
    QuotaDimension.IP_QUESTION: QuotaRejectionReason.IP_QUESTION_EXHAUSTED,
    QuotaDimension.SUPADATA_SESSION: QuotaRejectionReason.SUPADATA_SESSION_EXHAUSTED,
    QuotaDimension.SUPADATA_IP: QuotaRejectionReason.SUPADATA_IP_EXHAUSTED,
    QuotaDimension.SUPADATA_GLOBAL: QuotaRejectionReason.SUPADATA_GLOBAL_EXHAUSTED,
}

_DIMENSION_SCOPE: dict[QuotaDimension, DimensionScope] = {
    QuotaDimension.SESSION_INGEST: "session",
    QuotaDimension.SESSION_QUESTION: "session",
    QuotaDimension.IP_INGEST: "ip",
    QuotaDimension.IP_QUESTION: "ip",
    QuotaDimension.SUPADATA_SESSION: "session",
    QuotaDimension.SUPADATA_IP: "ip",
    QuotaDimension.SUPADATA_GLOBAL: "global",
}


class QuotaError(RuntimeError):
    """Base error for quota accounting engine invariants."""


class QuotaValidationError(ValueError):
    """Raised when quota policy, subject, identity, or operation inputs are invalid."""


def _require_positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise QuotaValidationError(f"{name} must be a positive integer.")
    return value


def _require_positive_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise QuotaValidationError(f"{name} must be a finite positive number.")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise QuotaValidationError(f"{name} must be a finite positive number.")
    return numeric


def _validate_owner_id(owner_id: object) -> str:
    if type(owner_id) is not str or not owner_id:
        raise QuotaValidationError("Invalid logical session owner identity.")
    if len(owner_id) > _MAX_OWNER_ID_CHARS:
        raise QuotaValidationError("Invalid logical session owner identity.")
    if owner_id != owner_id.strip():
        raise QuotaValidationError("Invalid logical session owner identity.")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in owner_id):
        raise QuotaValidationError("Invalid logical session owner identity.")
    return owner_id


def _validate_auth_credential_pair(
    auth_kind: object,
    credential_source: object,
) -> tuple[AuthKindLiteral, CredentialSource]:
    if type(auth_kind) is not str or type(credential_source) is not str:
        raise QuotaValidationError("Unsupported authentication or credential mode.")
    if (auth_kind, credential_source) not in _ALLOWED_AUTH_CREDENTIAL_PAIRS:
        raise QuotaValidationError("Unsupported authentication and credential combination.")
    return auth_kind, credential_source  # type: ignore[return-value]


def canonicalize_client_ip(client_ip: object) -> str:
    """Validate and canonicalize a trusted client IP string without echoing invalid values.

    Accepts canonical/uncompressed IPv4, IPv6 (including bracketed literals), IPv4:port,
    and the ``"unknown"`` fallback produced by ``backend.rate_limit.resolve_client_ip()``.
    IPv4-mapped IPv6 addresses (e.g. ``::ffff:192.0.2.1``) are normalized to IPv4 so
    dual-stack sockets share a single Tier B/C bucket. Raw comma-separated header strings
    and arbitrary hostnames are rejected.
    """
    if type(client_ip) is not str:
        raise QuotaValidationError("Invalid client IP identity.")
    if not client_ip or len(client_ip) > _MAX_CLIENT_IP_CHARS:
        raise QuotaValidationError("Invalid client IP identity.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in client_ip):
        raise QuotaValidationError("Invalid client IP identity.")
    cleaned = client_ip.strip()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        raise QuotaValidationError("Invalid client IP identity.")
    if cleaned.lower() == UNKNOWN_CLIENT_IP:
        return UNKNOWN_CLIENT_IP
    if "," in cleaned or "%" in cleaned:
        raise QuotaValidationError("Invalid client IP identity.")

    candidate = cleaned
    if candidate.startswith("[") and "]" in candidate:
        close_idx = candidate.index("]")
        remainder = candidate[close_idx + 1 :]
        if remainder:
            if not remainder.startswith(":"):
                raise QuotaValidationError("Invalid client IP identity.")
            port_str = remainder[1:]
            if not (port_str.isascii() and port_str.isdigit()):
                raise QuotaValidationError("Invalid client IP identity.")
            port = int(port_str)
            if not (1 <= port <= 65_535):
                raise QuotaValidationError("Invalid client IP identity.")
        candidate = candidate[1:close_idx]
    elif candidate.count(":") == 1 and "." in candidate:
        host_part, port_str = candidate.split(":", 1)
        if not (port_str.isascii() and port_str.isdigit()):
            raise QuotaValidationError("Invalid client IP identity.")
        port = int(port_str)
        if not (1 <= port <= 65_535):
            raise QuotaValidationError("Invalid client IP identity.")
        candidate = host_part

    try:
        ip_obj = ipaddress.ip_address(candidate)
    except ValueError as exc:
        raise QuotaValidationError("Invalid client IP identity.") from exc

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return str(ip_obj.ipv4_mapped)
    return str(ip_obj)


@dataclass(frozen=True, slots=True)
class QuotaPolicy:
    """Validated quota limits, rolling window duration, reservation TTL, and capacity bounds."""

    session_ingest_limit: int = DEFAULT_SESSION_INGEST_LIMIT
    session_question_limit: int = DEFAULT_SESSION_QUESTION_LIMIT
    ip_ingest_limit: int = DEFAULT_IP_INGEST_LIMIT
    ip_question_limit: int = DEFAULT_IP_QUESTION_LIMIT
    supadata_session_limit: int = DEFAULT_SUPADATA_SESSION_LIMIT
    supadata_ip_limit: int = DEFAULT_SUPADATA_IP_LIMIT
    supadata_global_limit: int = DEFAULT_SUPADATA_GLOBAL_LIMIT
    rolling_window_seconds: float = DEFAULT_ROLLING_WINDOW_SECONDS
    reservation_ttl_seconds: float = DEFAULT_RESERVATION_TTL_SECONDS
    max_session_buckets: int = DEFAULT_MAX_SESSION_BUCKETS
    max_ip_buckets: int = DEFAULT_MAX_IP_BUCKETS
    max_active_reservations: int = DEFAULT_MAX_ACTIVE_RESERVATIONS

    def __post_init__(self) -> None:
        _require_positive_int(self.session_ingest_limit, "session_ingest_limit")
        _require_positive_int(self.session_question_limit, "session_question_limit")
        _require_positive_int(self.ip_ingest_limit, "ip_ingest_limit")
        _require_positive_int(self.ip_question_limit, "ip_question_limit")
        _require_positive_int(self.supadata_session_limit, "supadata_session_limit")
        _require_positive_int(self.supadata_ip_limit, "supadata_ip_limit")
        _require_positive_int(self.supadata_global_limit, "supadata_global_limit")
        window = _require_positive_finite_float(
            self.rolling_window_seconds, "rolling_window_seconds"
        )
        ttl = _require_positive_finite_float(
            self.reservation_ttl_seconds, "reservation_ttl_seconds"
        )
        _require_positive_int(self.max_session_buckets, "max_session_buckets")
        _require_positive_int(self.max_ip_buckets, "max_ip_buckets")
        _require_positive_int(self.max_active_reservations, "max_active_reservations")
        object.__setattr__(self, "rolling_window_seconds", window)
        object.__setattr__(self, "reservation_ttl_seconds", ttl)

    def limit_for(self, dimension: QuotaDimension) -> int:
        if dimension is QuotaDimension.SESSION_INGEST:
            return self.session_ingest_limit
        if dimension is QuotaDimension.SESSION_QUESTION:
            return self.session_question_limit
        if dimension is QuotaDimension.IP_INGEST:
            return self.ip_ingest_limit
        if dimension is QuotaDimension.IP_QUESTION:
            return self.ip_question_limit
        if dimension is QuotaDimension.SUPADATA_SESSION:
            return self.supadata_session_limit
        if dimension is QuotaDimension.SUPADATA_IP:
            return self.supadata_ip_limit
        if dimension is QuotaDimension.SUPADATA_GLOBAL:
            return self.supadata_global_limit
        raise QuotaValidationError("Unsupported quota dimension.")


@dataclass(frozen=True, slots=True)
class QuotaSubject:
    """Validated non-secret identity attributes evaluated for quota enforcement.

    Must never contain API keys (or hashes of API keys), raw session cookies,
    passphrases, authorization headers, provider clients, or user content.
    ``owner_id`` represents the logical application session identity preserved
    across credential changes and session token rotations (not the cookie token).
    """

    owner_id: str = field(repr=False)
    auth_kind: AuthKindLiteral
    credential_source: CredentialSource
    client_ip: str = field(repr=False)

    def __post_init__(self) -> None:
        validated_owner = _validate_owner_id(self.owner_id)
        validated_auth, validated_source = _validate_auth_credential_pair(
            self.auth_kind, self.credential_source
        )
        canonical_ip = canonicalize_client_ip(self.client_ip)
        object.__setattr__(self, "owner_id", validated_owner)
        object.__setattr__(self, "auth_kind", validated_auth)
        object.__setattr__(self, "credential_source", validated_source)
        object.__setattr__(self, "client_ip", canonical_ip)

    @classmethod
    def from_execution_authorization(
        cls,
        authorization: ExecutionAuthorization,
        *,
        client_ip: str,
    ) -> QuotaSubject:
        """Build a QuotaSubject from an ExecutionAuthorization without copying its binding or key version."""
        if not isinstance(authorization, ExecutionAuthorization):
            raise QuotaValidationError("Invalid execution authorization.")
        return cls(
            owner_id=authorization.owner_id,
            auth_kind=authorization.auth_kind,
            credential_source=authorization.credential_source,
            client_ip=client_ip,
        )


def _resolve_dimensions(
    subject: QuotaSubject,
    operation: QuotaOperation,
) -> tuple[QuotaDimension, ...]:
    if type(subject) is not QuotaSubject:
        raise QuotaValidationError("Invalid quota subject.")
    if not isinstance(operation, QuotaOperation):
        raise QuotaValidationError("Unsupported quota operation.")
    _validate_auth_credential_pair(subject.auth_kind, subject.credential_source)

    is_anon_server = (
        subject.auth_kind == "anonymous"
        and subject.credential_source == CREDENTIAL_SOURCE_SERVER
    )
    if operation is QuotaOperation.GEMINI_INGEST:
        if is_anon_server:
            return (QuotaDimension.SESSION_INGEST, QuotaDimension.IP_INGEST)
        return (QuotaDimension.IP_INGEST,)
    if operation is QuotaOperation.GEMINI_QUESTION:
        if is_anon_server:
            return (QuotaDimension.SESSION_QUESTION, QuotaDimension.IP_QUESTION)
        return (QuotaDimension.IP_QUESTION,)
    if operation is QuotaOperation.SUPADATA_FALLBACK:
        return (
            QuotaDimension.SUPADATA_SESSION,
            QuotaDimension.SUPADATA_IP,
            QuotaDimension.SUPADATA_GLOBAL,
        )
    raise QuotaValidationError("Unsupported quota operation.")


@dataclass(frozen=True, slots=True)
class DimensionQuotaStatus:
    """Safe, non-secret status snapshot for a single quota dimension."""

    dimension: QuotaDimension
    scope: DimensionScope
    reset_policy: ResetPolicy
    limit: int
    used: int
    reserved: int
    remaining: int
    exhausted: bool
    window_seconds: float | None
    retry_after_seconds: int | None


@dataclass(frozen=True, slots=True)
class QuotaRejection:
    """Safe, non-secret rejection detail returned when admission is denied."""

    reason: QuotaRejectionReason
    operation: QuotaOperation
    dimension: QuotaDimension | None
    limit: int | None = None
    used: int | None = None
    reserved: int | None = None
    remaining: int | None = None
    retry_after_seconds: int | None = None
    window_seconds: float | None = None
    reset_policy: ResetPolicy | None = None


@dataclass(frozen=True, slots=True)
class QuotaInspection:
    """Safe, non-secret, read-only quota status for a subject and operation."""

    operation: QuotaOperation
    dimensions: tuple[DimensionQuotaStatus, ...]
    has_remaining_allowance: bool
    blocking_reason: QuotaRejectionReason | None = None
    blocking_dimension: QuotaDimension | None = None
    retry_after_seconds: int | None = None


class QuotaReservation:
    """Opaque, engine-bound, externally immutable reservation handle.

    Uses ``__slots__`` (no ``__dict__``) and rejects external attribute mutation,
    hashing, copying, and serialization. Holds zero raw IPs, session owner IDs,
    cookies, or credentials.
    """

    __slots__ = (
        "_engine_token",
        "_reservation_id",
        "_reservation_secret",
        "_operation",
        "_dimensions",
        "_created_at",
        "_expires_at",
        "_terminal_outcome",
    )
    __hash__ = None  # type: ignore[assignment]

    def __init__(
        self,
        *,
        engine_token: str,
        reservation_id: str,
        reservation_secret: str,
        operation: QuotaOperation,
        dimensions: tuple[QuotaDimension, ...],
        created_at: float,
        expires_at: float,
        _internal_token: object = None,
    ) -> None:
        if _internal_token is not _RESERVATION_INTERNAL_TOKEN:
            raise TypeError("QuotaReservation instances can only be issued by QuotaAccountingEngine.reserve().")
        object.__setattr__(self, "_engine_token", engine_token)
        object.__setattr__(self, "_reservation_id", reservation_id)
        object.__setattr__(self, "_reservation_secret", reservation_secret)
        object.__setattr__(self, "_operation", operation)
        object.__setattr__(self, "_dimensions", dimensions)
        object.__setattr__(self, "_created_at", created_at)
        object.__setattr__(self, "_expires_at", expires_at)
        object.__setattr__(self, "_terminal_outcome", None)

    @property
    def operation(self) -> QuotaOperation:
        return self._operation

    @property
    def dimensions(self) -> tuple[QuotaDimension, ...]:
        return self._dimensions

    @property
    def created_at(self) -> float:
        return self._created_at

    @property
    def expires_at(self) -> float:
        return self._expires_at

    def __setattr__(self, _name: str, _value: object) -> NoReturn:
        raise AttributeError("QuotaReservation is immutable.")

    def __delattr__(self, _name: str) -> NoReturn:
        raise AttributeError("QuotaReservation is immutable.")

    def __repr__(self) -> str:
        dims = tuple(dim.value for dim in self._dimensions)
        return (
            f"QuotaReservation(operation={self._operation.value!r}, "
            f"dimensions={dims!r}, expires_at={self._expires_at!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def __getstate__(self) -> NoReturn:
        raise TypeError("QuotaReservation cannot be serialized or copied.")

    def __reduce__(self) -> NoReturn:
        raise TypeError("QuotaReservation cannot be serialized or copied.")

    def __reduce_ex__(self, _protocol: object) -> NoReturn:
        raise TypeError("QuotaReservation cannot be serialized or copied.")

    def __copy__(self) -> NoReturn:
        raise TypeError("QuotaReservation cannot be serialized or copied.")

    def __deepcopy__(self, _memo: object) -> NoReturn:
        raise TypeError("QuotaReservation cannot be serialized or copied.")


@dataclass(frozen=True, slots=True)
class QuotaReservationResult:
    """Outcome of an atomic multi-dimensional ``reserve()`` call."""

    admitted: bool
    operation: QuotaOperation
    reservation: QuotaReservation | None = field(default=None, repr=False)
    rejection: QuotaRejection | None = None


@dataclass(frozen=True, slots=True)
class QuotaCommitResult:
    """Outcome of a ``commit()`` attempt.

    Callers may proceed to the applicable provider dispatch ONLY when
    ``committed`` is ``True`` (ensuring strictly-once consumption and preventing
    dispatch on stale, released, expired, forged, or foreign handles).
    """

    committed: bool
    state: ReservationState
    status: CommitStatus


@dataclass(frozen=True, slots=True)
class QuotaReleaseResult:
    """Outcome of a pre-dispatch ``release()`` attempt."""

    released: bool
    state: ReservationState
    status: ReleaseStatus


@dataclass(frozen=True, slots=True)
class QuotaEngineStats:
    """Non-secret resource footprint snapshot of the accounting engine."""

    session_buckets: int
    ip_buckets: int
    active_reservations: int
    active_reservation_owner_entries: int
    global_supadata_used: int
    global_supadata_reserved: int
    max_session_buckets: int
    max_ip_buckets: int
    max_active_reservations: int


@dataclass(slots=True)
class _SessionBucket:
    ingest_committed: int = 0
    ingest_reserved: int = 0
    question_committed: int = 0
    question_reserved: int = 0
    supadata_committed: int = 0
    supadata_reserved: int = 0
    last_gen: int = 0

    def is_empty(self) -> bool:
        return (
            self.ingest_committed == 0
            and self.ingest_reserved == 0
            and self.question_committed == 0
            and self.question_reserved == 0
            and self.supadata_committed == 0
            and self.supadata_reserved == 0
        )


@dataclass(slots=True)
class _RollingBucket:
    committed: deque[float] = field(default_factory=deque)
    reserved: int = 0

    def prune(self, cutoff: float) -> None:
        while self.committed and self.committed[0] <= cutoff:
            self.committed.popleft()

    def is_empty(self) -> bool:
        return not self.committed and self.reserved == 0


@dataclass(slots=True)
class _IpBucket:
    ingest: _RollingBucket = field(default_factory=_RollingBucket)
    question: _RollingBucket = field(default_factory=_RollingBucket)
    supadata: _RollingBucket = field(default_factory=_RollingBucket)

    def prune(self, cutoff: float) -> None:
        self.ingest.prune(cutoff)
        self.question.prune(cutoff)
        self.supadata.prune(cutoff)

    def is_empty(self) -> bool:
        return self.ingest.is_empty() and self.question.is_empty() and self.supadata.is_empty()


@dataclass(frozen=True, slots=True)
class _ActiveReservation:
    reservation_id: str
    secret: str
    operation: QuotaOperation
    dimensions: tuple[QuotaDimension, ...]
    owner_id: str
    client_ip: str | None
    created_at: float
    expires_at: float
    created_gen: int


def _deterministic_retry_after(
    *,
    used: int,
    reserved: int,
    limit: int,
    oldest_committed: float | None,
    window_seconds: float,
    now: float,
) -> int | None:
    """Return retry delay only when exhaustion is purely from committed rolling-window entries."""
    if used + reserved < limit:
        return None
    if reserved > 0 or used < limit or oldest_committed is None:
        return None
    remaining_seconds = (oldest_committed + window_seconds) - now
    if remaining_seconds <= 0.0:
        return None
    return max(1, math.ceil(remaining_seconds))


class QuotaAccountingEngine:
    """Thread-safe, bounded, process-local multi-dimensional quota accounting engine.

    Note: All state is process-local in memory. Process restarts reset all session,
    IP, and global counters, and independent workers do not share quota state.
    """

    def __init__(
        self,
        *,
        policy: QuotaPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if policy is not None and not isinstance(policy, QuotaPolicy):
            raise QuotaValidationError("policy must be a QuotaPolicy instance.")
        if not callable(clock):
            raise QuotaValidationError("clock must be callable.")
        self._policy = policy if policy is not None else QuotaPolicy()
        self._clock = clock
        self._engine_token = secrets.token_urlsafe(16)
        self._lock = threading.Lock()
        self._last_now: float | None = None
        self._generation = 0
        self._session_buckets: dict[str, _SessionBucket] = {}
        self._ip_buckets: dict[str, _IpBucket] = {}
        self._global_supadata = _RollingBucket()
        # OrderedDict preserves expiration order because clock is monotonic and TTL is uniform.
        self._active_reservations: OrderedDict[str, _ActiveReservation] = OrderedDict()
        self._active_by_owner: dict[str, set[str]] = {}

    @property
    def policy(self) -> QuotaPolicy:
        return self._policy

    def _read_clock_locked(self) -> float:
        raw = self._clock()
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise QuotaError("Quota clock must return a finite numeric timestamp.")
        now = float(raw)
        if not math.isfinite(now):
            raise QuotaError("Quota clock must return a finite numeric timestamp.")
        if self._last_now is not None and now < self._last_now:
            raise QuotaError("Quota clock must be monotonically non-decreasing.")
        self._last_now = now
        return now

    def _get_ip_rolling_bucket(self, bucket: _IpBucket, dimension: QuotaDimension) -> _RollingBucket:
        if dimension is QuotaDimension.IP_INGEST:
            return bucket.ingest
        if dimension is QuotaDimension.IP_QUESTION:
            return bucket.question
        if dimension is QuotaDimension.SUPADATA_IP:
            return bucket.supadata
        raise QuotaError("Dimension is not IP-scoped.")

    def _session_counts(self, bucket: _SessionBucket | None, dimension: QuotaDimension) -> tuple[int, int]:
        if bucket is None:
            return 0, 0
        if dimension is QuotaDimension.SESSION_INGEST:
            return bucket.ingest_committed, bucket.ingest_reserved
        if dimension is QuotaDimension.SESSION_QUESTION:
            return bucket.question_committed, bucket.question_reserved
        if dimension is QuotaDimension.SUPADATA_SESSION:
            return bucket.supadata_committed, bucket.supadata_reserved
        raise QuotaError("Dimension is not session-scoped.")

    def current_generation(self) -> int:
        """Return the engine's monotonic session-mutation watermark for safe snapshot pruning.

        When performing a defense-in-depth ``prune_inactive_sessions()`` sweep, callers
        MUST read ``current_generation()`` strictly *before* capturing the active-owner
        snapshot from the session store (without nesting session-store and quota locks).
        """
        with self._lock:
            return self._generation

    def _adjust_session_locked(
        self,
        owner_id: str,
        dimension: QuotaDimension,
        *,
        reserved_delta: int = 0,
        committed_delta: int = 0,
        last_gen: int | None = None,
    ) -> None:
        bucket = self._session_buckets.get(owner_id)
        if bucket is None:
            if reserved_delta < 0 or committed_delta < 0:
                raise QuotaError("Session quota bucket invariant violated.")
            bucket = _SessionBucket()
            self._session_buckets[owner_id] = bucket

        if dimension is QuotaDimension.SESSION_INGEST:
            bucket.ingest_reserved += reserved_delta
            bucket.ingest_committed += committed_delta
            if bucket.ingest_reserved < 0 or bucket.ingest_committed < 0:
                raise QuotaError("Session ingestion quota counter became negative.")
        elif dimension is QuotaDimension.SESSION_QUESTION:
            bucket.question_reserved += reserved_delta
            bucket.question_committed += committed_delta
            if bucket.question_reserved < 0 or bucket.question_committed < 0:
                raise QuotaError("Session question quota counter became negative.")
        elif dimension is QuotaDimension.SUPADATA_SESSION:
            bucket.supadata_reserved += reserved_delta
            bucket.supadata_committed += committed_delta
            if bucket.supadata_reserved < 0 or bucket.supadata_committed < 0:
                raise QuotaError("Session Supadata quota counter became negative.")
        else:
            raise QuotaError("Dimension is not session-scoped.")

        if last_gen is not None and last_gen > bucket.last_gen:
            bucket.last_gen = last_gen

        if bucket.is_empty():
            self._session_buckets.pop(owner_id, None)

    def _prune_ip_bucket_locked(self, client_ip: str, cutoff: float) -> _IpBucket | None:
        bucket = self._ip_buckets.get(client_ip)
        if bucket is None:
            return None
        bucket.prune(cutoff)
        if bucket.is_empty():
            self._ip_buckets.pop(client_ip, None)
            return None
        return bucket

    def _prune_all_ip_buckets_locked(self, cutoff: float) -> int:
        removed = 0
        for client_ip in list(self._ip_buckets):
            bucket = self._ip_buckets[client_ip]
            bucket.prune(cutoff)
            if bucket.is_empty():
                del self._ip_buckets[client_ip]
                removed += 1
        return removed

    def _detach_active_reservation_locked(self, reservation_id: str) -> _ActiveReservation | None:
        rec = self._active_reservations.pop(reservation_id, None)
        if rec is None:
            return None
        owner_set = self._active_by_owner.get(rec.owner_id)
        if owner_set is not None:
            owner_set.discard(reservation_id)
            if not owner_set:
                del self._active_by_owner[rec.owner_id]
        return rec

    def _release_record_reserved_locked(self, rec: _ActiveReservation, cutoff: float) -> None:
        for dimension in rec.dimensions:
            scope = _DIMENSION_SCOPE[dimension]
            if scope == "session":
                assert rec.owner_id is not None
                self._adjust_session_locked(rec.owner_id, dimension, reserved_delta=-1)
            elif scope == "ip":
                assert rec.client_ip is not None
                ip_bucket = self._ip_buckets.get(rec.client_ip)
                if ip_bucket is None:
                    raise QuotaError("IP quota bucket invariant violated.")
                rolling = self._get_ip_rolling_bucket(ip_bucket, dimension)
                rolling.reserved -= 1
                if rolling.reserved < 0:
                    raise QuotaError("IP reserved quota counter became negative.")
                ip_bucket.prune(cutoff)
                if ip_bucket.is_empty():
                    self._ip_buckets.pop(rec.client_ip, None)
            else:
                self._global_supadata.reserved -= 1
                if self._global_supadata.reserved < 0:
                    raise QuotaError("Global Supadata reserved counter became negative.")
                self._global_supadata.prune(cutoff)

    def _prune_expired_reservations_locked(self, now: float, cutoff: float) -> int:
        expired_count = 0
        while self._active_reservations:
            oldest_id, oldest_rec = next(iter(self._active_reservations.items()))
            if now < oldest_rec.expires_at:
                break
            self._detach_active_reservation_locked(oldest_id)
            self._release_record_reserved_locked(oldest_rec, cutoff)
            expired_count += 1
        return expired_count

    def _dimension_status_locked(
        self,
        dimension: QuotaDimension,
        *,
        owner_id: str,
        client_ip: str,
        now: float,
        cutoff: float,
    ) -> DimensionQuotaStatus:
        scope = _DIMENSION_SCOPE[dimension]
        limit = self._policy.limit_for(dimension)
        if scope == "session":
            used, reserved = self._session_counts(self._session_buckets.get(owner_id), dimension)
            remaining = max(0, limit - used - reserved)
            return DimensionQuotaStatus(
                dimension=dimension,
                scope="session",
                reset_policy="session",
                limit=limit,
                used=used,
                reserved=reserved,
                remaining=remaining,
                exhausted=(remaining == 0),
                window_seconds=None,
                retry_after_seconds=None,
            )

        if scope == "ip":
            ip_bucket = self._prune_ip_bucket_locked(client_ip, cutoff)
            rolling = self._get_ip_rolling_bucket(ip_bucket, dimension) if ip_bucket is not None else None
        else:
            self._global_supadata.prune(cutoff)
            rolling = self._global_supadata

        if rolling is None:
            used = 0
            reserved = 0
            oldest = None
        else:
            used = len(rolling.committed)
            reserved = rolling.reserved
            oldest = rolling.committed[0] if rolling.committed else None

        remaining = max(0, limit - used - reserved)
        window_seconds = self._policy.rolling_window_seconds
        retry_after = _deterministic_retry_after(
            used=used,
            reserved=reserved,
            limit=limit,
            oldest_committed=oldest,
            window_seconds=window_seconds,
            now=now,
        )
        return DimensionQuotaStatus(
            dimension=dimension,
            scope=scope,
            reset_policy="rolling_window",
            limit=limit,
            used=used,
            reserved=reserved,
            remaining=remaining,
            exhausted=(remaining == 0),
            window_seconds=window_seconds,
            retry_after_seconds=retry_after,
        )

    def inspect(
        self,
        subject: QuotaSubject,
        operation: QuotaOperation,
    ) -> QuotaInspection:
        """Inspect applicable quota dimensions without allocating buckets or consuming allowance."""
        dimensions = _resolve_dimensions(subject, operation)
        with self._lock:
            now = self._read_clock_locked()
            cutoff = now - self._policy.rolling_window_seconds
            self._prune_expired_reservations_locked(now, cutoff)
            statuses = tuple(
                self._dimension_status_locked(
                    dim,
                    owner_id=subject.owner_id,
                    client_ip=subject.client_ip,
                    now=now,
                    cutoff=cutoff,
                )
                for dim in dimensions
            )

        blocking_status = next((st for st in statuses if st.exhausted), None)
        if blocking_status is None:
            return QuotaInspection(
                operation=operation,
                dimensions=statuses,
                has_remaining_allowance=True,
            )
        return QuotaInspection(
            operation=operation,
            dimensions=statuses,
            has_remaining_allowance=False,
            blocking_reason=_DIMENSION_EXHAUSTED_REASON[blocking_status.dimension],
            blocking_dimension=blocking_status.dimension,
            retry_after_seconds=blocking_status.retry_after_seconds,
        )

    def reserve(
        self,
        subject: QuotaSubject,
        operation: QuotaOperation,
    ) -> QuotaReservationResult:
        """Atomically check all applicable dimensions and reserve capacity or reject without partial mutation."""
        dimensions = _resolve_dimensions(subject, operation)
        needs_session = any(_DIMENSION_SCOPE[dim] == "session" for dim in dimensions)
        needs_ip = any(_DIMENSION_SCOPE[dim] == "ip" for dim in dimensions)

        with self._lock:
            now = self._read_clock_locked()
            cutoff = now - self._policy.rolling_window_seconds
            self._prune_expired_reservations_locked(now, cutoff)

            # Step 1: Check every applicable quota dimension before creating any bucket.
            for dim in dimensions:
                status = self._dimension_status_locked(
                    dim,
                    owner_id=subject.owner_id,
                    client_ip=subject.client_ip,
                    now=now,
                    cutoff=cutoff,
                )
                if status.exhausted:
                    return QuotaReservationResult(
                        admitted=False,
                        operation=operation,
                        reservation=None,
                        rejection=QuotaRejection(
                            reason=_DIMENSION_EXHAUSTED_REASON[dim],
                            operation=operation,
                            dimension=dim,
                            limit=status.limit,
                            used=status.used,
                            reserved=status.reserved,
                            remaining=status.remaining,
                            retry_after_seconds=status.retry_after_seconds,
                            window_seconds=status.window_seconds,
                            reset_policy=status.reset_policy,
                        ),
                    )

            # Step 2: Check bounded infrastructure capacities without evicting active records.
            if len(self._active_reservations) >= self._policy.max_active_reservations:
                return QuotaReservationResult(
                    admitted=False,
                    operation=operation,
                    reservation=None,
                    rejection=QuotaRejection(
                        reason=QuotaRejectionReason.CAPACITY_EXHAUSTED,
                        operation=operation,
                        dimension=None,
                    ),
                )
            if (
                needs_session
                and subject.owner_id not in self._session_buckets
                and len(self._session_buckets) >= self._policy.max_session_buckets
            ):
                return QuotaReservationResult(
                    admitted=False,
                    operation=operation,
                    reservation=None,
                    rejection=QuotaRejection(
                        reason=QuotaRejectionReason.CAPACITY_EXHAUSTED,
                        operation=operation,
                        dimension=None,
                    ),
                )
            if needs_ip and subject.client_ip not in self._ip_buckets:
                if len(self._ip_buckets) >= self._policy.max_ip_buckets:
                    self._prune_all_ip_buckets_locked(cutoff)
                if len(self._ip_buckets) >= self._policy.max_ip_buckets:
                    return QuotaReservationResult(
                        admitted=False,
                        operation=operation,
                        reservation=None,
                        rejection=QuotaRejection(
                            reason=QuotaRejectionReason.CAPACITY_EXHAUSTED,
                            operation=operation,
                            dimension=None,
                        ),
                    )

            # Step 3: Prepare unique identifiers, record, and handle before mutating any state.
            reservation_id: str | None = None
            for _ in range(_MAX_RESERVATION_ID_ATTEMPTS):
                candidate_id = secrets.token_urlsafe(16)
                if candidate_id not in self._active_reservations:
                    reservation_id = candidate_id
                    break
            if reservation_id is None:
                raise QuotaError("Unable to allocate a unique reservation identifier.")

            reservation_secret = secrets.token_urlsafe(16)
            expires_at = now + self._policy.reservation_ttl_seconds
            next_gen = self._generation + 1
            record = _ActiveReservation(
                reservation_id=reservation_id,
                secret=reservation_secret,
                operation=operation,
                dimensions=dimensions,
                owner_id=subject.owner_id,
                client_ip=subject.client_ip if needs_ip else None,
                created_at=now,
                expires_at=expires_at,
                created_gen=next_gen,
            )
            handle = QuotaReservation(
                engine_token=self._engine_token,
                reservation_id=reservation_id,
                reservation_secret=reservation_secret,
                operation=operation,
                dimensions=dimensions,
                created_at=now,
                expires_at=expires_at,
                _internal_token=_RESERVATION_INTERNAL_TOKEN,
            )

            # Step 4: Commit reservation mutations atomically with rollback on unexpected failure.
            prev_generation = self._generation
            existing_session_bucket = self._session_buckets.get(subject.owner_id)
            prev_session_last_gen = (
                existing_session_bucket.last_gen if existing_session_bucket is not None else 0
            )
            applied_dimensions: list[QuotaDimension] = []
            inserted_active_res = False
            owner_set_existed = subject.owner_id in self._active_by_owner
            inserted_owner_res_id = False
            try:
                for dim in dimensions:
                    scope = _DIMENSION_SCOPE[dim]
                    if scope == "session":
                        self._adjust_session_locked(
                            subject.owner_id,
                            dim,
                            reserved_delta=1,
                            last_gen=next_gen,
                        )
                    elif scope == "ip":
                        ip_bucket = self._ip_buckets.get(subject.client_ip)
                        if ip_bucket is None:
                            ip_bucket = _IpBucket()
                            self._ip_buckets[subject.client_ip] = ip_bucket
                        self._get_ip_rolling_bucket(ip_bucket, dim).reserved += 1
                    else:
                        self._global_supadata.reserved += 1
                    applied_dimensions.append(dim)

                if reservation_id in self._active_reservations:
                    raise QuotaError("Reservation identifier collision detected.")
                self._active_reservations[reservation_id] = record
                inserted_active_res = True
                owner_set = self._active_by_owner.setdefault(record.owner_id, set())
                owner_set.add(reservation_id)
                inserted_owner_res_id = True
                self._generation = next_gen
            except BaseException:
                if inserted_owner_res_id:
                    existing_owner_set = self._active_by_owner.get(record.owner_id)
                    if existing_owner_set is not None:
                        existing_owner_set.discard(reservation_id)
                        if not existing_owner_set:
                            self._active_by_owner.pop(record.owner_id, None)
                elif not owner_set_existed:
                    existing_owner_set = self._active_by_owner.get(record.owner_id)
                    if existing_owner_set is not None and not existing_owner_set:
                        self._active_by_owner.pop(record.owner_id, None)
                if inserted_active_res:
                    self._active_reservations.pop(reservation_id, None)
                for dim in reversed(applied_dimensions):
                    scope = _DIMENSION_SCOPE[dim]
                    if scope == "session":
                        self._adjust_session_locked(
                            subject.owner_id,
                            dim,
                            reserved_delta=-1,
                        )
                    elif scope == "ip":
                        ip_bucket = self._ip_buckets.get(subject.client_ip)
                        if ip_bucket is not None:
                            rolling = self._get_ip_rolling_bucket(ip_bucket, dim)
                            rolling.reserved = max(0, rolling.reserved - 1)
                            ip_bucket.prune(cutoff)
                            if ip_bucket.is_empty():
                                self._ip_buckets.pop(subject.client_ip, None)
                    else:
                        self._global_supadata.reserved = max(
                            0, self._global_supadata.reserved - 1
                        )
                restored_bucket = self._session_buckets.get(subject.owner_id)
                if restored_bucket is not None and existing_session_bucket is not None:
                    restored_bucket.last_gen = prev_session_last_gen
                self._generation = prev_generation
                raise

            return QuotaReservationResult(
                admitted=True,
                operation=operation,
                reservation=handle,
                rejection=None,
            )

    def is_reservation_active(self, reservation: object) -> bool:
        """Return True iff ``reservation`` is currently active and unexpired without consuming it."""
        if type(reservation) is not QuotaReservation:
            return False
        if not hmac.compare_digest(reservation._engine_token, self._engine_token):
            return False
        with self._lock:
            now = self._read_clock_locked()
            cutoff = now - self._policy.rolling_window_seconds
            self._prune_expired_reservations_locked(now, cutoff)
            rec = self._active_reservations.get(reservation._reservation_id)
            if rec is None:
                return False
            return (
                hmac.compare_digest(rec.secret, reservation._reservation_secret)
                and rec.operation is reservation._operation
                and rec.dimensions == reservation._dimensions
            )

    def commit(self, reservation: object) -> QuotaCommitResult:
        """Atomically consume a valid active reservation exactly once before provider dispatch.

        Rolling-window expiration is measured from the commit timestamp.
        """
        if type(reservation) is not QuotaReservation:
            return QuotaCommitResult(
                committed=False,
                state=ReservationState.RELEASED,
                status="invalid",
            )
        if not hmac.compare_digest(reservation._engine_token, self._engine_token):
            return QuotaCommitResult(
                committed=False,
                state=ReservationState.RELEASED,
                status="foreign",
            )

        with self._lock:
            now = self._read_clock_locked()
            cutoff = now - self._policy.rolling_window_seconds
            self._prune_expired_reservations_locked(now, cutoff)

            rec = self._active_reservations.get(reservation._reservation_id)
            if rec is None:
                terminal = reservation._terminal_outcome
                if terminal is ReservationState.COMMITTED:
                    return QuotaCommitResult(
                        committed=False,
                        state=ReservationState.COMMITTED,
                        status="already_committed",
                    )
                if terminal is ReservationState.RELEASED:
                    return QuotaCommitResult(
                        committed=False,
                        state=ReservationState.RELEASED,
                        status="already_released",
                    )
                if now >= reservation._expires_at:
                    object.__setattr__(reservation, "_terminal_outcome", ReservationState.RELEASED)
                    return QuotaCommitResult(
                        committed=False,
                        state=ReservationState.RELEASED,
                        status="expired",
                    )
                object.__setattr__(reservation, "_terminal_outcome", ReservationState.RELEASED)
                return QuotaCommitResult(
                    committed=False,
                    state=ReservationState.RELEASED,
                    status="invalid",
                )

            if (
                not hmac.compare_digest(rec.secret, reservation._reservation_secret)
                or rec.operation is not reservation._operation
                or rec.dimensions != reservation._dimensions
            ):
                return QuotaCommitResult(
                    committed=False,
                    state=ReservationState.RELEASED,
                    status="invalid",
                )

            self._detach_active_reservation_locked(rec.reservation_id)
            next_gen = self._generation + 1
            for dim in rec.dimensions:
                scope = _DIMENSION_SCOPE[dim]
                if scope == "session":
                    assert rec.owner_id is not None
                    self._adjust_session_locked(
                        rec.owner_id,
                        dim,
                        reserved_delta=-1,
                        committed_delta=1,
                        last_gen=next_gen,
                    )
                elif scope == "ip":
                    assert rec.client_ip is not None
                    ip_bucket = self._ip_buckets.get(rec.client_ip)
                    if ip_bucket is None:
                        raise QuotaError("IP quota bucket invariant violated.")
                    rolling = self._get_ip_rolling_bucket(ip_bucket, dim)
                    rolling.reserved -= 1
                    if rolling.reserved < 0:
                        raise QuotaError("IP reserved quota counter became negative.")
                    rolling.prune(cutoff)
                    rolling.committed.append(now)
                else:
                    self._global_supadata.reserved -= 1
                    if self._global_supadata.reserved < 0:
                        raise QuotaError("Global Supadata reserved counter became negative.")
                    self._global_supadata.prune(cutoff)
                    self._global_supadata.committed.append(now)
            self._generation = next_gen

            object.__setattr__(reservation, "_terminal_outcome", ReservationState.COMMITTED)
            return QuotaCommitResult(
                committed=True,
                state=ReservationState.COMMITTED,
                status="committed",
            )

    def release(self, reservation: object) -> QuotaReleaseResult:
        """Safely release an undispatched active reservation without refunding committed usage."""
        if type(reservation) is not QuotaReservation:
            return QuotaReleaseResult(
                released=False,
                state=ReservationState.RELEASED,
                status="invalid",
            )
        if not hmac.compare_digest(reservation._engine_token, self._engine_token):
            return QuotaReleaseResult(
                released=False,
                state=ReservationState.RELEASED,
                status="foreign",
            )

        with self._lock:
            now = self._read_clock_locked()
            cutoff = now - self._policy.rolling_window_seconds
            self._prune_expired_reservations_locked(now, cutoff)

            rec = self._active_reservations.get(reservation._reservation_id)
            if rec is None:
                terminal = reservation._terminal_outcome
                if terminal is ReservationState.COMMITTED:
                    return QuotaReleaseResult(
                        released=False,
                        state=ReservationState.COMMITTED,
                        status="already_committed",
                    )
                if terminal is ReservationState.RELEASED:
                    return QuotaReleaseResult(
                        released=False,
                        state=ReservationState.RELEASED,
                        status="already_released",
                    )
                if now >= reservation._expires_at:
                    object.__setattr__(reservation, "_terminal_outcome", ReservationState.RELEASED)
                    return QuotaReleaseResult(
                        released=False,
                        state=ReservationState.RELEASED,
                        status="expired",
                    )
                object.__setattr__(reservation, "_terminal_outcome", ReservationState.RELEASED)
                return QuotaReleaseResult(
                    released=False,
                    state=ReservationState.RELEASED,
                    status="invalid",
                )

            if (
                not hmac.compare_digest(rec.secret, reservation._reservation_secret)
                or rec.operation is not reservation._operation
                or rec.dimensions != reservation._dimensions
            ):
                return QuotaReleaseResult(
                    released=False,
                    state=ReservationState.RELEASED,
                    status="invalid",
                )

            self._detach_active_reservation_locked(rec.reservation_id)
            self._release_record_reserved_locked(rec, cutoff)
            object.__setattr__(reservation, "_terminal_outcome", ReservationState.RELEASED)
            return QuotaReleaseResult(
                released=True,
                state=ReservationState.RELEASED,
                status="released",
            )

    def _remove_session_locked(self, owner_id: str, cutoff: float) -> tuple[bool, int]:
        cancelled_reservations = 0
        owner_res_ids = list(self._active_by_owner.get(owner_id, ()))
        for res_id in owner_res_ids:
            rec = self._detach_active_reservation_locked(res_id)
            if rec is not None:
                self._release_record_reserved_locked(rec, cutoff)
                cancelled_reservations += 1
        removed_bucket = self._session_buckets.pop(owner_id, None) is not None
        return removed_bucket, cancelled_reservations

    def remove_session(self, owner_id: str) -> int:
        """Drop session-scoped quota state while preserving shared IP and global committed usage.

        Cancels any still-``RESERVED`` (undispatched) reservations owned by ``owner_id``
        so shared IP/global reserved capacity is never leaked. Returns the number of
        cancelled active reservations.
        """
        validated_owner = _validate_owner_id(owner_id)
        with self._lock:
            now = self._read_clock_locked()
            cutoff = now - self._policy.rolling_window_seconds
            self._prune_expired_reservations_locked(now, cutoff)
            _removed_bucket, cancelled = self._remove_session_locked(validated_owner, cutoff)
            return cancelled

    def prune_inactive_sessions(
        self,
        active_owner_ids: AbstractSet[str],
        *,
        before_generation: int,
    ) -> int:
        """Reclaim session buckets and undispatched reservations for expired/evicted sessions.

        Callers MUST capture ``before_generation = engine.current_generation()`` strictly
        *before* snapshotting ``active_owner_ids`` from the session store, without holding
        or nesting both locks simultaneously. Any session with quota activity (reservation
        or commitment) after ``before_generation`` is skipped so a stale snapshot can never
        replenish a newly created session's allowance or cancel a legitimate new reservation.

        Preserves all committed IP and global rolling-window usage. Returns the count
        of removed session buckets (plus sessions with only cancelled reservations).
        """
        if not isinstance(active_owner_ids, AbstractSet):
            raise QuotaValidationError("active_owner_ids must be a set of owner IDs.")
        if type(before_generation) is not int or before_generation < 0:
            raise QuotaValidationError("before_generation must be a non-negative integer.")
        with self._lock:
            if before_generation > self._generation:
                raise QuotaValidationError("before_generation cannot exceed current engine generation.")
            now = self._read_clock_locked()
            cutoff = now - self._policy.rolling_window_seconds
            self._prune_expired_reservations_locked(now, cutoff)
            stale_owners = {
                owner
                for owner in (
                    set(self._session_buckets.keys()) | set(self._active_by_owner.keys())
                )
                if owner not in active_owner_ids
            }
            removed_sessions = 0
            for owner in stale_owners:
                bucket = self._session_buckets.get(owner)
                bucket_gen = bucket.last_gen if bucket is not None else 0
                active_res_gen = max(
                    (
                        self._active_reservations[rid].created_gen
                        for rid in self._active_by_owner.get(owner, ())
                    ),
                    default=0,
                )
                if max(bucket_gen, active_res_gen) > before_generation:
                    continue
                removed_bucket, cancelled = self._remove_session_locked(owner, cutoff)
                if removed_bucket or cancelled > 0:
                    removed_sessions += 1
            return removed_sessions

    def prune_expired(self) -> int:
        """Deterministically reclaim expired reservations and fully expired rolling-window buckets."""
        with self._lock:
            now = self._read_clock_locked()
            cutoff = now - self._policy.rolling_window_seconds
            expired_reservations = self._prune_expired_reservations_locked(now, cutoff)
            reclaimed_ip_buckets = self._prune_all_ip_buckets_locked(cutoff)
            self._global_supadata.prune(cutoff)
            return expired_reservations + reclaimed_ip_buckets

    def stats(self) -> QuotaEngineStats:
        """Return non-secret accounting engine footprint metrics without mutating usage."""
        with self._lock:
            return QuotaEngineStats(
                session_buckets=len(self._session_buckets),
                ip_buckets=len(self._ip_buckets),
                active_reservations=len(self._active_reservations),
                active_reservation_owner_entries=len(self._active_by_owner),
                global_supadata_used=len(self._global_supadata.committed),
                global_supadata_reserved=self._global_supadata.reserved,
                max_session_buckets=self._policy.max_session_buckets,
                max_ip_buckets=self._policy.max_ip_buckets,
                max_active_reservations=self._policy.max_active_reservations,
            )
