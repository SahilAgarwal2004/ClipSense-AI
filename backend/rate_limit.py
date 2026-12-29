"""Process-local login throttling, API rate limiting, chat concurrency, and request size limits."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import ipaddress
import math
import os
import threading
import time

from fastapi import Request

TRUST_PROXY_HEADERS_ENV = "CLIPSENSE_TRUST_PROXY_HEADERS"
TRUSTED_PROXY_IPS_ENV = "CLIPSENSE_TRUSTED_PROXY_IPS"

LOGIN_MAX_FAILURES_ENV = "CLIPSENSE_LOGIN_MAX_FAILURES"
LOGIN_FAILURE_WINDOW_SECONDS_ENV = "CLIPSENSE_LOGIN_FAILURE_WINDOW_SECONDS"
LOGIN_COOLDOWN_SECONDS_ENV = "CLIPSENSE_LOGIN_COOLDOWN_SECONDS"
LOGIN_RATE_LIMIT_ENV = "CLIPSENSE_LOGIN_RATE_LIMIT"
AUTH_CONTROL_RATE_LIMIT_ENV = "CLIPSENSE_AUTH_CONTROL_RATE_LIMIT"
ANONYMOUS_BOOTSTRAP_RATE_LIMIT_ENV = "CLIPSENSE_ANONYMOUS_BOOTSTRAP_RATE_LIMIT"
ANONYMOUS_BOOTSTRAP_GLOBAL_LIMIT_ENV = "CLIPSENSE_ANONYMOUS_BOOTSTRAP_GLOBAL_LIMIT"
ANONYMOUS_BOOTSTRAP_WINDOW_SECONDS_ENV = "CLIPSENSE_ANONYMOUS_BOOTSTRAP_WINDOW_SECONDS"

RATE_LIMIT_WINDOW_SECONDS_ENV = "CLIPSENSE_RATE_LIMIT_WINDOW_SECONDS"
RATE_INGEST_PER_SESSION_ENV = "CLIPSENSE_RATE_INGEST_PER_SESSION"
RATE_INGEST_GLOBAL_ENV = "CLIPSENSE_RATE_INGEST_GLOBAL"
RATE_INGEST_WINDOW_SECONDS_ENV = "CLIPSENSE_RATE_INGEST_WINDOW_SECONDS"

RATE_CHAT_PER_SESSION_ENV = "CLIPSENSE_RATE_CHAT_PER_SESSION"
RATE_CHAT_GLOBAL_ENV = "CLIPSENSE_RATE_CHAT_GLOBAL"
RATE_CHAT_WINDOW_SECONDS_ENV = "CLIPSENSE_RATE_CHAT_WINDOW_SECONDS"

RATE_RESET_PER_SESSION_ENV = "CLIPSENSE_RATE_RESET_PER_SESSION"
RATE_RESET_GLOBAL_ENV = "CLIPSENSE_RATE_RESET_GLOBAL"
RATE_LIMIT_MAX_BUCKETS_ENV = "CLIPSENSE_RATE_LIMIT_MAX_BUCKETS"

MAX_CONCURRENT_CHAT_PER_SESSION_ENV = "CLIPSENSE_MAX_CONCURRENT_CHAT_PER_SESSION"
MAX_CONCURRENT_CHAT_GLOBAL_ENV = "CLIPSENSE_MAX_CONCURRENT_CHAT_GLOBAL"

MAX_REQUEST_BODY_BYTES_ENV = "CLIPSENSE_MAX_REQUEST_BODY_BYTES"
MAX_PASSPHRASE_CHARS_ENV = "CLIPSENSE_MAX_PASSPHRASE_CHARS"
MAX_VIDEO_URL_CHARS_ENV = "CLIPSENSE_MAX_VIDEO_URL_CHARS"
MAX_CHAT_QUESTION_CHARS_ENV = "CLIPSENSE_MAX_CHAT_QUESTION_CHARS"
MAX_CHAT_HISTORY_ITEMS_ENV = "CLIPSENSE_MAX_CHAT_HISTORY_ITEMS"
MAX_CHAT_TURN_CHARS_ENV = "CLIPSENSE_MAX_CHAT_TURN_CHARS"
MAX_CHAT_HISTORY_CHARS_ENV = "CLIPSENSE_MAX_CHAT_HISTORY_CHARS"

DEFAULT_LOGIN_MAX_FAILURES = 5
DEFAULT_LOGIN_FAILURE_WINDOW_SECONDS = 300
DEFAULT_LOGIN_COOLDOWN_SECONDS = 60
DEFAULT_LOGIN_RATE_LIMIT = 20
DEFAULT_AUTH_CONTROL_RATE_LIMIT = 60
DEFAULT_ANONYMOUS_BOOTSTRAP_RATE_LIMIT = 10
DEFAULT_ANONYMOUS_BOOTSTRAP_GLOBAL_LIMIT = 120
DEFAULT_ANONYMOUS_BOOTSTRAP_WINDOW_SECONDS = 600

DEFAULT_RATE_LIMIT_WINDOW_SECONDS = 60
DEFAULT_RATE_INGEST_PER_SESSION = 5
DEFAULT_RATE_INGEST_GLOBAL = 15
DEFAULT_RATE_INGEST_WINDOW_SECONDS = 300
DEFAULT_RATE_CHAT_PER_SESSION = 20
DEFAULT_RATE_CHAT_GLOBAL = 60
DEFAULT_RATE_CHAT_WINDOW_SECONDS = 60
DEFAULT_RATE_RESET_PER_SESSION = 30
DEFAULT_RATE_RESET_GLOBAL = 120
DEFAULT_RATE_LIMIT_MAX_BUCKETS = 2000

DEFAULT_MAX_CONCURRENT_CHAT_PER_SESSION = 4
DEFAULT_MAX_CONCURRENT_CHAT_GLOBAL = 8

DEFAULT_MAX_REQUEST_BODY_BYTES = 65_536
DEFAULT_MAX_PASSPHRASE_CHARS = 256
DEFAULT_MAX_VIDEO_URL_CHARS = 512
DEFAULT_MAX_CHAT_QUESTION_CHARS = 2000
DEFAULT_MAX_CHAT_HISTORY_ITEMS = 12
DEFAULT_MAX_CHAT_TURN_CHARS = 2000
DEFAULT_MAX_CHAT_HISTORY_CHARS = 8000


def parse_env_int(
    name: str,
    default: int,
    *,
    min_value: int = 1,
    max_value: int | None = None,
) -> int:
    """Parse an integer env var with safe fallback on invalid text and range clamping."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
    except ValueError:
        return default
    if parsed < min_value:
        return min_value
    if max_value is not None and parsed > max_value:
        return max_value
    return parsed


def parse_env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean env var with safe fallback on unrecognized values."""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_trusted_proxy_networks(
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


def _normalize_ip(candidate: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not isinstance(candidate, str):
        return None
    cleaned = candidate.strip()
    if not cleaned:
        return None
    if cleaned.startswith("[") and "]" in cleaned:
        cleaned = cleaned[1 : cleaned.index("]")]
    elif cleaned.count(":") == 1 and "." in cleaned:
        cleaned = cleaned.split(":", 1)[0]
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        return None


def _ip_in_networks(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address | None,
    networks: Sequence[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    if ip_obj is None:
        return False
    return any(ip_obj in net for net in networks)


def is_trusted_proxy_request(request: Request) -> bool:
    """Return True only when proxy headers are enabled AND peer matches an explicit CIDR."""
    if not parse_env_bool(TRUST_PROXY_HEADERS_ENV, False):
        return False

    trusted_raw = os.getenv(TRUSTED_PROXY_IPS_ENV, "").strip()
    if not trusted_raw:
        return False
    trusted_networks = _parse_trusted_proxy_networks(trusted_raw)
    if not trusted_networks:
        return False

    direct_host = (
        request.client.host.strip()
        if request.client is not None and isinstance(request.client.host, str)
        else ""
    )
    direct_ip = _normalize_ip(direct_host)
    return _ip_in_networks(direct_ip, trusted_networks)


def resolve_client_ip(request: Request) -> str:
    """Resolve client IP without blindly trusting X-Forwarded-For headers.

    Proxy trust assumptions:
    - By default (`CLIPSENSE_TRUST_PROXY_HEADERS=false`), forwarded headers are ignored
      and the direct TCP peer (`request.client.host`) is returned.
    - When `CLIPSENSE_TRUST_PROXY_HEADERS=true`, `X-Forwarded-For` / `X-Real-IP` are
      honored ONLY if `CLIPSENSE_TRUSTED_PROXY_IPS` contains at least one valid IP/CIDR
      matching the direct TCP peer. Empty or invalid CIDR lists fail closed.
    - When walking `X-Forwarded-For`, hops are scanned right-to-left (appended by edge
      proxies) skipping configured trusted proxies so a spoofed left-most value cannot
      bypass rate limits.
    """
    direct_host = (
        request.client.host.strip()
        if request.client is not None and isinstance(request.client.host, str)
        else ""
    )
    direct_ip = _normalize_ip(direct_host)
    fallback = str(direct_ip) if direct_ip is not None else (direct_host or "unknown")

    if not is_trusted_proxy_request(request):
        return fallback

    trusted_raw = os.getenv(TRUSTED_PROXY_IPS_ENV, "").strip()
    trusted_networks = _parse_trusted_proxy_networks(trusted_raw)

    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        hops = [part.strip() for part in xff.split(",") if part.strip()]
        for hop in reversed(hops):
            hop_ip = _normalize_ip(hop)
            if hop_ip is None:
                continue
            if trusted_networks and _ip_in_networks(hop_ip, trusted_networks):
                continue
            return str(hop_ip)

    real_ip = _normalize_ip(request.headers.get("x-real-ip", ""))
    if real_ip is not None:
        return str(real_ip)

    return fallback


class RateLimitExceededError(RuntimeError):
    """Raised when a throttling or rate-limit threshold is exceeded."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: int = 1,
        code: str = "rate_limit_exceeded",
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, int(retry_after_seconds))
        self.code = code


class ChatConcurrencyExceededError(RateLimitExceededError):
    """Raised when per-session or global concurrent Q&A slots are exhausted."""

    def __init__(
        self,
        message: str = "Too many active chat requests right now. Please wait for one to finish.",
        *,
        retry_after_seconds: int = 2,
    ) -> None:
        super().__init__(
            message,
            retry_after_seconds=retry_after_seconds,
            code="chat_concurrency_exceeded",
        )


class RequestBodyTooLargeError(RuntimeError):
    """Raised when an HTTP request body exceeds the application byte cap."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"Request body exceeds maximum allowed size of {max_bytes} bytes.")
        self.max_bytes = max_bytes


@dataclass(frozen=True)
class RequestLimits:
    """Validated request body and schema bounds."""

    max_body_bytes: int
    max_passphrase_chars: int
    max_video_url_chars: int
    max_chat_question_chars: int
    max_chat_history_items: int
    max_chat_turn_chars: int
    max_chat_history_chars: int


def get_request_limits() -> RequestLimits:
    """Resolve current request validation bounds from environment variables."""
    return RequestLimits(
        max_body_bytes=parse_env_int(
            MAX_REQUEST_BODY_BYTES_ENV,
            DEFAULT_MAX_REQUEST_BODY_BYTES,
            min_value=1024,
            max_value=10_485_760,
        ),
        max_passphrase_chars=parse_env_int(
            MAX_PASSPHRASE_CHARS_ENV,
            DEFAULT_MAX_PASSPHRASE_CHARS,
            min_value=16,
            max_value=4096,
        ),
        max_video_url_chars=parse_env_int(
            MAX_VIDEO_URL_CHARS_ENV,
            DEFAULT_MAX_VIDEO_URL_CHARS,
            min_value=32,
            max_value=4096,
        ),
        max_chat_question_chars=parse_env_int(
            MAX_CHAT_QUESTION_CHARS_ENV,
            DEFAULT_MAX_CHAT_QUESTION_CHARS,
            min_value=100,
            max_value=20_000,
        ),
        max_chat_history_items=parse_env_int(
            MAX_CHAT_HISTORY_ITEMS_ENV,
            DEFAULT_MAX_CHAT_HISTORY_ITEMS,
            min_value=1,
            max_value=100,
        ),
        max_chat_turn_chars=parse_env_int(
            MAX_CHAT_TURN_CHARS_ENV,
            DEFAULT_MAX_CHAT_TURN_CHARS,
            min_value=100,
            max_value=20_000,
        ),
        max_chat_history_chars=parse_env_int(
            MAX_CHAT_HISTORY_CHARS_ENV,
            DEFAULT_MAX_CHAT_HISTORY_CHARS,
            min_value=200,
            max_value=100_000,
        ),
    )


@dataclass
class _LoginAttemptRecord:
    failures: deque[float]
    cooldown_until: float = 0.0
    last_seen: float = 0.0


class LoginAttemptTracker:
    """Bounded thread-safe per-IP failed login tracker with cooldown and expiry."""

    def __init__(
        self,
        *,
        max_failures: int | None = None,
        failure_window_seconds: int | None = None,
        cooldown_seconds: int | None = None,
        max_records: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._explicit_max_failures = max_failures
        self._explicit_failure_window = failure_window_seconds
        self._explicit_cooldown = cooldown_seconds
        self._explicit_max_records = max_records
        self._clock = clock
        self._lock = threading.Lock()
        self._records: OrderedDict[str, _LoginAttemptRecord] = OrderedDict()

    @property
    def max_failures(self) -> int:
        if self._explicit_max_failures is not None:
            return max(1, self._explicit_max_failures)
        return parse_env_int(
            LOGIN_MAX_FAILURES_ENV,
            DEFAULT_LOGIN_MAX_FAILURES,
            min_value=1,
            max_value=100,
        )

    @property
    def failure_window_seconds(self) -> int:
        if self._explicit_failure_window is not None:
            return max(1, self._explicit_failure_window)
        return parse_env_int(
            LOGIN_FAILURE_WINDOW_SECONDS_ENV,
            DEFAULT_LOGIN_FAILURE_WINDOW_SECONDS,
            min_value=5,
            max_value=86_400,
        )

    @property
    def cooldown_seconds(self) -> int:
        if self._explicit_cooldown is not None:
            return max(1, self._explicit_cooldown)
        return parse_env_int(
            LOGIN_COOLDOWN_SECONDS_ENV,
            DEFAULT_LOGIN_COOLDOWN_SECONDS,
            min_value=1,
            max_value=3600,
        )

    @property
    def max_records(self) -> int:
        if self._explicit_max_records is not None:
            return max(1, self._explicit_max_records)
        return parse_env_int(
            RATE_LIMIT_MAX_BUCKETS_ENV,
            DEFAULT_RATE_LIMIT_MAX_BUCKETS,
            min_value=10,
            max_value=100_000,
        )

    def _prune_locked(self, now: float, window_seconds: int) -> None:
        cutoff = now - window_seconds
        stale_keys: list[str] = []
        for ip_key, rec in self._records.items():
            while rec.failures and rec.failures[0] <= cutoff:
                rec.failures.popleft()
            if rec.cooldown_until <= now and not rec.failures:
                stale_keys.append(ip_key)
        for key in stale_keys:
            self._records.pop(key, None)

        cap = self.max_records
        while len(self._records) > cap:
            self._records.popitem(last=False)

    def check_allowed(self, client_ip: str) -> None:
        """Raise RateLimitExceededError if client_ip is currently in login cooldown."""
        now = self._clock()
        window = self.failure_window_seconds
        with self._lock:
            self._prune_locked(now, window)
            rec = self._records.get(client_ip)
            if rec is None:
                return
            self._records.move_to_end(client_ip)
            if rec.cooldown_until > now:
                retry_after = max(1, math.ceil(rec.cooldown_until - now))
                raise RateLimitExceededError(
                    "Too many failed login attempts. Please wait before trying again.",
                    retry_after_seconds=retry_after,
                    code="login_throttled",
                )

    def record_failure(self, client_ip: str) -> None:
        """Record a failed login attempt and activate bounded cooldown after max failures."""
        now = self._clock()
        window = self.failure_window_seconds
        limit = self.max_failures
        cooldown = self.cooldown_seconds
        cap = self.max_records

        with self._lock:
            self._prune_locked(now, window)
            rec = self._records.get(client_ip)
            if rec is None:
                while len(self._records) >= cap:
                    self._records.popitem(last=False)
                rec = _LoginAttemptRecord(failures=deque(), cooldown_until=0.0, last_seen=now)
                self._records[client_ip] = rec
            else:
                self._records.move_to_end(client_ip)

            rec.last_seen = now
            rec.failures.append(now)
            if len(rec.failures) >= limit:
                rec.cooldown_until = max(rec.cooldown_until, now + cooldown)
                rec.failures.clear()

    def record_success(self, client_ip: str) -> None:
        """Clear failed-attempt history for client_ip on a valid login."""
        with self._lock:
            self._records.pop(client_ip, None)

    def tracked_ip_count(self) -> int:
        now = self._clock()
        window = self.failure_window_seconds
        with self._lock:
            self._prune_locked(now, window)
            return len(self._records)

    def clear_all(self) -> None:
        with self._lock:
            self._records.clear()


@dataclass
class _RateBucket:
    timestamps: deque[float]
    window_seconds: int


class SlidingWindowRateLimiter:
    """Bounded thread-safe sliding-window rate limiter supporting atomic multi-scope checks."""

    def __init__(
        self,
        *,
        max_buckets: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._explicit_max_buckets = max_buckets
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: OrderedDict[tuple[str, str], _RateBucket] = OrderedDict()

    @property
    def max_buckets(self) -> int:
        if self._explicit_max_buckets is not None:
            return max(1, self._explicit_max_buckets)
        return parse_env_int(
            RATE_LIMIT_MAX_BUCKETS_ENV,
            DEFAULT_RATE_LIMIT_MAX_BUCKETS,
            min_value=10,
            max_value=100_000,
        )

    def _prune_expired_locked(self, now: float) -> None:
        empty_keys: list[tuple[str, str]] = []
        for bucket_key, bucket in self._buckets.items():
            cutoff = now - bucket.window_seconds
            while bucket.timestamps and bucket.timestamps[0] <= cutoff:
                bucket.timestamps.popleft()
            if not bucket.timestamps:
                empty_keys.append(bucket_key)
        for key in empty_keys:
            self._buckets.pop(key, None)

    def check_and_consume(
        self,
        rules: Sequence[tuple[str, str, int, int, str]],
    ) -> None:
        """Atomically verify all `(scope, key, limit, window_s, message)` rules and record hits.

        Because verification happens across all rules before appending timestamps, a
        rejected global check never consumes a caller's per-session allowance.
        """
        now = self._clock()
        cap = self.max_buckets
        with self._lock:
            if len(self._buckets) >= cap:
                self._prune_expired_locked(now)

            for scope, subject_key, limit, window_seconds, message in rules:
                bucket_key = (scope, subject_key)
                bucket = self._buckets.get(bucket_key)
                if bucket is None:
                    continue
                bucket.window_seconds = window_seconds
                cutoff = now - window_seconds
                while bucket.timestamps and bucket.timestamps[0] <= cutoff:
                    bucket.timestamps.popleft()
                if not bucket.timestamps:
                    self._buckets.pop(bucket_key, None)
                    continue
                if len(bucket.timestamps) >= limit:
                    retry_after = max(1, math.ceil((bucket.timestamps[0] + window_seconds) - now))
                    raise RateLimitExceededError(
                        message,
                        retry_after_seconds=retry_after,
                        code="rate_limit_exceeded",
                    )

            for scope, subject_key, _limit, window_seconds, _message in rules:
                bucket_key = (scope, subject_key)
                bucket = self._buckets.get(bucket_key)
                if bucket is None:
                    while len(self._buckets) >= cap:
                        self._buckets.popitem(last=False)
                    bucket = _RateBucket(timestamps=deque(), window_seconds=window_seconds)
                    self._buckets[bucket_key] = bucket
                else:
                    bucket.window_seconds = window_seconds
                    self._buckets.move_to_end(bucket_key)
                bucket.timestamps.append(now)

    def bucket_count(self) -> int:
        now = self._clock()
        with self._lock:
            self._prune_expired_locked(now)
            return len(self._buckets)

    def clear_all(self) -> None:
        with self._lock:
            self._buckets.clear()


class ChatConcurrencyPermit:
    """Idempotent permit guard released cleanly on completion, error, cancel, or GC."""

    def __init__(self, release_fn: Callable[[], None]) -> None:
        self._lock = threading.Lock()
        self._released = False
        self._release_fn = release_fn

    def release(self) -> bool:
        with self._lock:
            if self._released:
                return False
            self._released = True
        self._release_fn()
        return True


class ChatConcurrencyLimiter:
    """Process-local bounded concurrency limiter for stateful, stateless, and streaming chat."""

    def __init__(
        self,
        *,
        max_per_session: int | None = None,
        max_global: int | None = None,
    ) -> None:
        self._explicit_per_session = max_per_session
        self._explicit_global = max_global
        self._lock = threading.Lock()
        self._global_active = 0
        self._session_active: dict[str, int] = {}

    @property
    def max_per_session(self) -> int:
        if self._explicit_per_session is not None:
            return max(1, self._explicit_per_session)
        return parse_env_int(
            MAX_CONCURRENT_CHAT_PER_SESSION_ENV,
            DEFAULT_MAX_CONCURRENT_CHAT_PER_SESSION,
            min_value=1,
            max_value=64,
        )

    @property
    def max_global(self) -> int:
        if self._explicit_global is not None:
            return max(1, self._explicit_global)
        return parse_env_int(
            MAX_CONCURRENT_CHAT_GLOBAL_ENV,
            DEFAULT_MAX_CONCURRENT_CHAT_GLOBAL,
            min_value=1,
            max_value=256,
        )

    def acquire(self, owner_id: str) -> ChatConcurrencyPermit:
        """Acquire both per-session and global Q&A slots or fail fast without blocking."""
        session_cap = self.max_per_session
        global_cap = self.max_global
        with self._lock:
            current_session = self._session_active.get(owner_id, 0)
            if current_session >= session_cap:
                raise ChatConcurrencyExceededError(
                    "Too many concurrent chat requests in this session. Please wait a moment and try again.",
                    retry_after_seconds=2,
                )
            if self._global_active >= global_cap:
                raise ChatConcurrencyExceededError(
                    "The assistant is currently busy handling other requests. Please try again shortly.",
                    retry_after_seconds=3,
                )
            self._session_active[owner_id] = current_session + 1
            self._global_active += 1

        def _release() -> None:
            with self._lock:
                self._global_active = max(0, self._global_active - 1)
                remaining = self._session_active.get(owner_id, 0) - 1
                if remaining <= 0:
                    self._session_active.pop(owner_id, None)
                else:
                    self._session_active[owner_id] = remaining

        return ChatConcurrencyPermit(_release)

    def snapshot(self) -> tuple[int, int]:
        """Return `(global_active, tracked_session_keys)` for deterministic tests."""
        with self._lock:
            return self._global_active, len(self._session_active)

    def clear_all(self) -> None:
        with self._lock:
            self._global_active = 0
            self._session_active.clear()


class AbuseProtectionCoordinator:
    """App-scoped coordinator combining login throttling, API rate limits, and chat concurrency."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        login_tracker: LoginAttemptTracker | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        chat_concurrency: ChatConcurrencyLimiter | None = None,
    ) -> None:
        self.login_tracker = (
            login_tracker if login_tracker is not None else LoginAttemptTracker(clock=clock)
        )
        self.rate_limiter = (
            rate_limiter if rate_limiter is not None else SlidingWindowRateLimiter(clock=clock)
        )
        self.chat_concurrency = (
            chat_concurrency if chat_concurrency is not None else ChatConcurrencyLimiter()
        )

    def check_login_allowed(self, client_ip: str) -> None:
        """Enforce per-IP login request rate limit and failed-attempt cooldown."""
        window = parse_env_int(
            RATE_LIMIT_WINDOW_SECONDS_ENV,
            DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
            min_value=5,
            max_value=86_400,
        )
        login_rate = parse_env_int(
            LOGIN_RATE_LIMIT_ENV,
            DEFAULT_LOGIN_RATE_LIMIT,
            min_value=1,
            max_value=1000,
        )
        self.login_tracker.check_allowed(client_ip)
        self.rate_limiter.check_and_consume(
            [
                (
                    "login_ip",
                    client_ip,
                    login_rate,
                    window,
                    "Too many login attempts from this network. Please wait before trying again.",
                )
            ]
        )

    def record_login_failure(self, client_ip: str) -> None:
        self.login_tracker.record_failure(client_ip)

    def record_login_success(self, client_ip: str) -> None:
        self.login_tracker.record_success(client_ip)

    def check_auth_control_rate(self, client_ip: str, *, action: str) -> None:
        """Rate-limit session status and logout endpoints per IP."""
        window = parse_env_int(
            RATE_LIMIT_WINDOW_SECONDS_ENV,
            DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
            min_value=5,
            max_value=86_400,
        )
        limit = parse_env_int(
            AUTH_CONTROL_RATE_LIMIT_ENV,
            DEFAULT_AUTH_CONTROL_RATE_LIMIT,
            min_value=1,
            max_value=2000,
        )
        self.rate_limiter.check_and_consume(
            [
                (
                    f"auth_{action}_ip",
                    client_ip,
                    limit,
                    window,
                    "Too many authentication requests. Please wait a moment and try again.",
                )
            ]
        )

    def check_anonymous_bootstrap_rate(self, client_ip: str) -> None:
        """Throttle new anonymous session creation per IP and globally."""
        window = parse_env_int(
            ANONYMOUS_BOOTSTRAP_WINDOW_SECONDS_ENV,
            DEFAULT_ANONYMOUS_BOOTSTRAP_WINDOW_SECONDS,
            min_value=5,
            max_value=86_400,
        )
        per_ip_limit = parse_env_int(
            ANONYMOUS_BOOTSTRAP_RATE_LIMIT_ENV,
            DEFAULT_ANONYMOUS_BOOTSTRAP_RATE_LIMIT,
            min_value=1,
            max_value=1000,
        )
        global_limit = parse_env_int(
            ANONYMOUS_BOOTSTRAP_GLOBAL_LIMIT_ENV,
            DEFAULT_ANONYMOUS_BOOTSTRAP_GLOBAL_LIMIT,
            min_value=1,
            max_value=5000,
        )
        self.rate_limiter.check_and_consume(
            [
                (
                    "anon_bootstrap_ip",
                    client_ip,
                    per_ip_limit,
                    window,
                    "Too many demo sessions started from this network. Please wait before trying again.",
                ),
                (
                    "anon_bootstrap_global",
                    "__global__",
                    global_limit,
                    window,
                    "Demo capacity is busy right now. Please wait a moment and try again.",
                ),
            ]
        )

    def check_ingest_rate(self, owner_id: str) -> None:
        """Enforce per-session and global rate limits for video ingestion."""
        window = parse_env_int(
            RATE_INGEST_WINDOW_SECONDS_ENV,
            DEFAULT_RATE_INGEST_WINDOW_SECONDS,
            min_value=5,
            max_value=86_400,
        )
        per_session = parse_env_int(
            RATE_INGEST_PER_SESSION_ENV,
            DEFAULT_RATE_INGEST_PER_SESSION,
            min_value=1,
            max_value=500,
        )
        global_limit = parse_env_int(
            RATE_INGEST_GLOBAL_ENV,
            DEFAULT_RATE_INGEST_GLOBAL,
            min_value=1,
            max_value=2000,
        )
        self.rate_limiter.check_and_consume(
            [
                (
                    "ingest_session",
                    owner_id,
                    per_session,
                    window,
                    "Video submission limit reached for this session. Please wait before submitting another video.",
                ),
                (
                    "ingest_global",
                    "__global__",
                    global_limit,
                    window,
                    "Video processing demand is high right now. Please wait before submitting another video.",
                ),
            ]
        )

    def check_chat_rate(self, owner_id: str) -> None:
        """Enforce shared per-session and global rate limits across sync and streaming chat."""
        window = parse_env_int(
            RATE_CHAT_WINDOW_SECONDS_ENV,
            DEFAULT_RATE_CHAT_WINDOW_SECONDS,
            min_value=5,
            max_value=86_400,
        )
        per_session = parse_env_int(
            RATE_CHAT_PER_SESSION_ENV,
            DEFAULT_RATE_CHAT_PER_SESSION,
            min_value=1,
            max_value=1000,
        )
        global_limit = parse_env_int(
            RATE_CHAT_GLOBAL_ENV,
            DEFAULT_RATE_CHAT_GLOBAL,
            min_value=1,
            max_value=5000,
        )
        self.rate_limiter.check_and_consume(
            [
                (
                    "chat_session",
                    owner_id,
                    per_session,
                    window,
                    "Too many questions sent in a short time. Please wait a moment before asking again.",
                ),
                (
                    "chat_global",
                    "__global__",
                    global_limit,
                    window,
                    "The assistant is receiving high demand right now. Please wait a moment before trying again.",
                ),
            ]
        )

    def check_reset_rate(self, owner_id: str) -> None:
        """Enforce per-session and global rate limits for conversation resets."""
        window = parse_env_int(
            RATE_LIMIT_WINDOW_SECONDS_ENV,
            DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
            min_value=5,
            max_value=86_400,
        )
        per_session = parse_env_int(
            RATE_RESET_PER_SESSION_ENV,
            DEFAULT_RATE_RESET_PER_SESSION,
            min_value=1,
            max_value=1000,
        )
        global_limit = parse_env_int(
            RATE_RESET_GLOBAL_ENV,
            DEFAULT_RATE_RESET_GLOBAL,
            min_value=1,
            max_value=5000,
        )
        self.rate_limiter.check_and_consume(
            [
                (
                    "reset_session",
                    owner_id,
                    per_session,
                    window,
                    "Too many chat reset requests. Please wait a moment.",
                ),
                (
                    "reset_global",
                    "__global__",
                    global_limit,
                    window,
                    "Too many reset requests right now. Please wait a moment.",
                ),
            ]
        )

    def acquire_chat_permit(self, owner_id: str) -> ChatConcurrencyPermit:
        return self.chat_concurrency.acquire(owner_id)

    def clear_all(self) -> None:
        self.login_tracker.clear_all()
        self.rate_limiter.clear_all()
        self.chat_concurrency.clear_all()
