"""Internal non-secret execution authorization and short-lived credential snapshot types.

Separates queued operation ownership (``ExecutionAuthorization``) from just-in-time
credential resolution (``ExecutionCredentialSnapshot``) without loading environment
configuration, registering server secrets, or constructing provider SDK clients.

Linearization note for future Task 3B/3C integration:
``InMemorySessionStore.resolve_execution_credentials()`` linearizes revalidation
under ``InMemorySessionStore._lock`` and returns an immutable operation-local
snapshot without holding locks across I/O or awaits. Future callers must place
the final ``resolve_execution_credentials()`` gate immediately before each
distinct provider dispatch; immutable snapshots alone do not eliminate the
check-to-dispatch race window after the lock is released.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, NoReturn

CredentialSource = Literal["server", "visitor"]
AuthKindLiteral = Literal["anonymous", "passphrase"]

CREDENTIAL_SOURCE_SERVER: CredentialSource = "server"
CREDENTIAL_SOURCE_VISITOR: CredentialSource = "visitor"

_SNAPSHOT_INTERNAL_TOKEN = object()


class ExecutionAuthorizationError(RuntimeError):
    """Base safe internal error for execution authorization and credential resolution."""


class ExecutionSessionUnavailableError(ExecutionAuthorizationError):
    """Raised when the owning session is missing, expired, invalidated, evicted, or rotated."""


class ExecutionAuthModeIncompatibleError(ExecutionAuthorizationError):
    """Raised when the active authentication mode or session kind cannot authorize execution."""


class ExecutionOwnershipMismatchError(ExecutionAuthorizationError):
    """Raised when an execution authorization is invalid or mismatches the active session."""


class StaleExecutionAuthorizationError(ExecutionAuthorizationError):
    """Raised when credential source or key version changed after authorization capture."""


class ExecutionCredentialUnavailableError(ExecutionAuthorizationError):
    """Raised when required credential state cannot be safely resolved."""


@dataclass(frozen=True, slots=True)
class ExecutionAuthorization:
    """Immutable non-secret internal authority captured when an operation is accepted.

    Contains only opaque owner identity, authentication kind, selected credential
    source, captured key version, and a private non-bearer session binding.
    Must never contain API keys, browser session cookies, ``Settings``,
    ``ServerSecretBundle``, SDK clients, mutable session records, or closures.
    """

    owner_id: str
    auth_kind: AuthKindLiteral
    credential_source: CredentialSource
    key_version: int
    _session_binding: str = field(repr=False)

    def __post_init__(self) -> None:
        if type(self.owner_id) is not str or not self.owner_id:
            raise ValueError("Invalid execution authorization owner identity.")
        if self.auth_kind not in ("anonymous", "passphrase"):
            raise ValueError("Invalid execution authorization auth kind.")
        if self.credential_source not in (CREDENTIAL_SOURCE_SERVER, CREDENTIAL_SOURCE_VISITOR):
            raise ValueError("Invalid execution authorization credential source.")
        if type(self.key_version) is not int or self.key_version < 0:
            raise ValueError("Invalid execution authorization key version.")
        if type(self._session_binding) is not str or not self._session_binding:
            raise ValueError("Invalid execution authorization session binding.")


class ExecutionCredentialSnapshot:
    """Private, short-lived, immutable credential snapshot resolved at dispatch time.

    Uses ``__slots__`` (no ``__dict__`` and not a dataclass) and rejects attribute
    mutation, hashing, pickling, and copying to reduce accidental exposure or caching.
    """

    __slots__ = ("_credential_source", "_key_version", "_visitor_api_key")
    __hash__ = None  # type: ignore[assignment]

    def __init__(
        self,
        *,
        credential_source: CredentialSource,
        key_version: int,
        visitor_api_key: str | None,
        _internal_token: object = None,
    ) -> None:
        if _internal_token is not _SNAPSHOT_INTERNAL_TOKEN:
            raise TypeError(
                "Use ExecutionCredentialSnapshot.for_server() or for_visitor()."
            )
        if credential_source not in (CREDENTIAL_SOURCE_SERVER, CREDENTIAL_SOURCE_VISITOR):
            raise ExecutionCredentialUnavailableError("Credential state is unavailable.")
        if type(key_version) is not int or key_version < 0:
            raise ExecutionCredentialUnavailableError("Credential state is unavailable.")
        if credential_source == CREDENTIAL_SOURCE_VISITOR:
            if type(visitor_api_key) is not str or not visitor_api_key:
                raise ExecutionCredentialUnavailableError("Credential state is unavailable.")
        elif visitor_api_key is not None:
            raise ExecutionCredentialUnavailableError("Credential state is unavailable.")

        object.__setattr__(self, "_credential_source", credential_source)
        object.__setattr__(self, "_key_version", key_version)
        object.__setattr__(self, "_visitor_api_key", visitor_api_key)

    @classmethod
    def for_server(cls, *, key_version: int) -> ExecutionCredentialSnapshot:
        """Create a credential-free snapshot selecting the server credential source."""
        return cls(
            credential_source=CREDENTIAL_SOURCE_SERVER,
            key_version=key_version,
            visitor_api_key=None,
            _internal_token=_SNAPSHOT_INTERNAL_TOKEN,
        )

    @classmethod
    def for_visitor(
        cls,
        api_key: str,
        *,
        key_version: int,
    ) -> ExecutionCredentialSnapshot:
        """Create a short-lived snapshot carrying a validated visitor API key."""
        return cls(
            credential_source=CREDENTIAL_SOURCE_VISITOR,
            key_version=key_version,
            visitor_api_key=api_key,
            _internal_token=_SNAPSHOT_INTERNAL_TOKEN,
        )

    @property
    def credential_source(self) -> CredentialSource:
        return self._credential_source

    @property
    def key_version(self) -> int:
        return self._key_version

    @property
    def uses_visitor_credential(self) -> bool:
        return self._credential_source == CREDENTIAL_SOURCE_VISITOR

    def require_visitor_api_key(self) -> str:
        """Return the operation-local visitor API key strictly for visitor snapshots."""
        if (
            self._credential_source != CREDENTIAL_SOURCE_VISITOR
            or type(self._visitor_api_key) is not str
            or not self._visitor_api_key
        ):
            raise ExecutionCredentialUnavailableError(
                "Visitor credential is unavailable for this execution snapshot."
            )
        return self._visitor_api_key

    def __setattr__(self, _name: str, _value: object) -> NoReturn:
        raise AttributeError("ExecutionCredentialSnapshot is immutable.")

    def __delattr__(self, _name: str) -> NoReturn:
        raise AttributeError("ExecutionCredentialSnapshot is immutable.")

    def __repr__(self) -> str:
        return (
            f"ExecutionCredentialSnapshot("
            f"credential_source={self._credential_source!r}, "
            f"key_version={self._key_version}, "
            f"has_visitor_api_key={self._visitor_api_key is not None})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    def __getstate__(self) -> NoReturn:
        raise TypeError("ExecutionCredentialSnapshot cannot be serialized or copied.")

    def __reduce__(self) -> NoReturn:
        raise TypeError("ExecutionCredentialSnapshot cannot be serialized or copied.")

    def __reduce_ex__(self, _protocol: object) -> NoReturn:
        raise TypeError("ExecutionCredentialSnapshot cannot be serialized or copied.")

    def __copy__(self) -> NoReturn:
        raise TypeError("ExecutionCredentialSnapshot cannot be serialized or copied.")

    def __deepcopy__(self, _memo: object) -> NoReturn:
        raise TypeError("ExecutionCredentialSnapshot cannot be serialized or copied.")
