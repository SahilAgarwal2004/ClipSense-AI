"""RAG chain construction for ClipSense."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
import math
from operator import itemgetter
import sys
import threading
from typing import Any, Self, cast
from urllib.parse import urlsplit

from google.genai import Client as GenAIClient
from google.genai.types import HttpOptions
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableConfig,
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai._common import get_user_agent
from langchain_google_genai.chat_models import _ClientCleanup, _is_gemini_3_or_later
from pydantic import SecretStr, model_validator

from services.clipsense.config import (
    ConfigurationError,
    LLM_MODEL,
    LLM_TEMPERATURE,
    MAX_RETRIES,
    REQUEST_TIMEOUT,
)
from services.clipsense.conversation import escape_conversation_delimiters
from services.clipsense.errors import (
    EmptyLLMResponseError,
    GEMINI_API_EXCEPTIONS,
    GeminiAPIError,
    extract_secret_values,
    to_gemini_api_error,
)
from services.clipsense.prompts import create_conversational_qa_prompt, create_qa_prompt
from services.clipsense.timestamp_grounding import (
    GroundedAnswer,
    RetrievedSource,
    build_retrieved_sources,
    detect_answer_abstention,
)

_RETRIEVED_DOCS_SINK: ContextVar[list[Document] | None] = ContextVar(
    "clipsense_retrieved_docs_sink",
    default=None,
)

_VALID_COMPLETION_ERROR_CODES = frozenset(
    {
        "response_truncated",
        "response_blocked",
        "provider_error",
    }
)
_VALID_FINISH_REASONS = frozenset({"STOP"})
_INCONCLUSIVE_FINISH_REASONS = frozenset({"FINISH_REASON_UNSPECIFIED"})
_GOOGLE_PROVIDER_METADATA_KEYS = frozenset(
    {
        "model_name",
        "safety_ratings",
        "prompt_feedback",
    }
)
_TRUNCATED_FINISH_REASONS = frozenset({"MAX_TOKENS"})
_BLOCKED_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "PROHIBITED_CONTENT",
        "BLOCKLIST",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
    }
)


class ProviderCompletionError(GeminiAPIError):
    """Raised when the LLM provider truncates, blocks, or fails to confirm completion."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        finish_reason: str | None = None,
    ) -> None:
        if code not in _VALID_COMPLETION_ERROR_CODES:
            raise ValueError(f"Invalid completion error code: {code!r}")
        super().__init__(message)
        self.code = code
        self.finish_reason = finish_reason


def _normalize_finish_reason(raw_reason: Any) -> str:
    """Normalize a finish_reason enum or string into an uppercase token."""
    if raw_reason is None:
        return ""
    value = getattr(raw_reason, "name", raw_reason)
    return str(value).strip().upper()


class MissingPipelineDependencyError(RuntimeError):
    """Raised when an operation-local embeddings or LLM dependency is missing on a decoupled pipeline."""


class ClientLifecycleError(RuntimeError):
    """Raised when deterministic SDK transport closure fails or cannot run safely on the current context."""


def _unwrap_sdk_targets(client_owner: object) -> tuple[object, object | None, object | None]:
    inner_target = getattr(client_owner, "_inner", client_owner)
    sdk_client = getattr(inner_target, "client", None)
    if sdk_client is None or sdk_client is inner_target:
        sdk_client = inner_target if getattr(inner_target, "_api_client", None) is not None else None
    api_client = getattr(sdk_client, "_api_client", None) if sdk_client is not None else None
    return inner_target, sdk_client, api_client


def _has_open_sdk_sync_transport(client_owner: object) -> bool:
    _, _, api_client = _unwrap_sdk_targets(client_owner)
    if api_client is None:
        return False
    http_options = getattr(api_client, "_http_options", None)
    if getattr(http_options, "httpx_client", None) is not None:
        return False
    sync_http = getattr(api_client, "_httpx_client", None)
    return sync_http is not None and getattr(sync_http, "is_closed", True) is False


def _has_open_sdk_async_transport(client_owner: object) -> bool:
    _, _, api_client = _unwrap_sdk_targets(client_owner)
    if api_client is None:
        return False
    http_options = getattr(api_client, "_http_options", None)
    if getattr(http_options, "httpx_async_client", None) is None:
        async_http = getattr(api_client, "_async_httpx_client", None)
        if async_http is not None and getattr(async_http, "is_closed", True) is False:
            return True
    if getattr(http_options, "aiohttp_client", None) is None:
        aiohttp_sessions = getattr(api_client, "_aiohttp_sessions", None)
        if isinstance(aiohttp_sessions, Mapping):
            for sess in aiohttp_sessions.values():
                if getattr(sess, "closed", True) is False:
                    return True
    return False


def _get_bound_async_loop(client_owner: object) -> asyncio.AbstractEventLoop | None:
    inner_target, _, api_client = _unwrap_sdk_targets(client_owner)
    cleanup_token = getattr(inner_target, "_client_cleanup", None)
    bound_loop = getattr(cleanup_token, "_async_loop", None) if cleanup_token is not None else None
    if isinstance(bound_loop, asyncio.AbstractEventLoop):
        return bound_loop
    if api_client is not None:
        aiohttp_sessions = getattr(api_client, "_aiohttp_sessions", None)
        if isinstance(aiohttp_sessions, Mapping):
            for loop in aiohttp_sessions.keys():
                if isinstance(loop, asyncio.AbstractEventLoop):
                    return loop
    return None


def _close_sync_transport_only(
    client_owner: object,
    *,
    invoke_owner_close: bool = True,
) -> list[BaseException]:
    """Synchronously close owner/SDK sync transports, returning any raised errors."""
    errors: list[BaseException] = []
    inner_target, sdk_client, _ = _unwrap_sdk_targets(client_owner)

    if invoke_owner_close:
        close_fn = getattr(client_owner, "close", None)
        if callable(close_fn) and close_fn is not None:
            try:
                close_fn()
            except Exception as exc:
                errors.append(exc)

    if inner_target is not client_owner:
        inner_close = getattr(inner_target, "close", None)
        if callable(inner_close):
            try:
                inner_close()
            except Exception as exc:
                errors.append(exc)

    if sdk_client is not None and sdk_client is not client_owner and sdk_client is not inner_target:
        sdk_close = getattr(sdk_client, "close", None)
        if callable(sdk_close):
            try:
                sdk_close()
            except Exception as exc:
                errors.append(exc)

    return errors


async def _close_async_transport_only(
    client_owner: object,
    *,
    include_owner_aclose: bool = True,
    close_sync_before_aclose: bool = False,
) -> list[BaseException]:
    """Asynchronously close owner/SDK async transports (and optionally sync), letting CancelledError propagate."""
    errors: list[BaseException] = []
    inner_target, sdk_client, _ = _unwrap_sdk_targets(client_owner)

    if close_sync_before_aclose:
        errors.extend(_close_sync_transport_only(client_owner, invoke_owner_close=False))

    if include_owner_aclose:
        aclose_fn = getattr(client_owner, "aclose", None)
        if callable(aclose_fn):
            try:
                await aclose_fn()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(exc)

    if inner_target is not client_owner:
        inner_aclose = getattr(inner_target, "aclose", None)
        if callable(inner_aclose):
            try:
                await inner_aclose()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(exc)

    if sdk_client is not None:
        aio_client = getattr(sdk_client, "aio", None)
        aio_aclose = getattr(aio_client, "aclose", None) if aio_client is not None else None
        if callable(aio_aclose) and _has_open_sdk_async_transport(client_owner):
            try:
                await aio_aclose()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(exc)

    return errors


def close_operation_client_sync(
    client_owner: object,
    *,
    suppress_errors: bool | None = None,
) -> None:
    """Deterministically close synchronous and unbound unused async SDK transports off-loop.

    - Never calls ``asyncio.run()`` inside an active event loop or schedules fire-and-forget tasks.
    - Never silently skips an open async transport bound to an event loop or left open on a loop.
    - When ``suppress_errors`` is None, preserves any actively unwinding exception on the stack
      without masking it; otherwise raises :class:`ClientLifecycleError` if closure fails or requires async.
    """
    if client_owner is None:
        return

    masking_active_exception = (
        (sys.exc_info()[1] is not None) if suppress_errors is None else suppress_errors
    )

    if isinstance(client_owner, ManagedStreamingLLM):
        errors: list[BaseException] = []
        try:
            client_owner.close(suppress_errors=False)
        except Exception as exc:
            errors.append(exc)
    else:
        errors = _close_sync_transport_only(client_owner, invoke_owner_close=True)

    if _has_open_sdk_sync_transport(client_owner):
        errors.append(
            ClientLifecycleError("Synchronous SDK transport remained open after close().")
        )

    if _has_open_sdk_async_transport(client_owner):
        bound_loop = _get_bound_async_loop(client_owner)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if bound_loop is not None:
            errors.append(
                ClientLifecycleError(
                    "Cannot synchronously close client whose async transport is bound to an event loop; "
                    "await close_operation_client_async() on the owning loop."
                )
            )
        elif running_loop is not None:
            errors.append(
                ClientLifecycleError(
                    "Cannot synchronously close open async SDK transport while an event loop is running; "
                    "await close_operation_client_async()."
                )
            )
        else:
            try:
                async_errors = asyncio.run(
                    _close_async_transport_only(
                        client_owner,
                        include_owner_aclose=not isinstance(client_owner, ManagedStreamingLLM),
                        close_sync_before_aclose=False,
                    )
                )
                errors.extend(async_errors)
            except Exception as exc:
                errors.append(exc)
            if _has_open_sdk_async_transport(client_owner):
                errors.append(
                    ClientLifecycleError(
                        "Async SDK transport remained open after synchronous off-loop closure."
                    )
                )

    if errors and not masking_active_exception:
        first_err = errors[0]
        if isinstance(first_err, ClientLifecycleError):
            raise first_err
        raise ClientLifecycleError(
            f"Failed to close operation client cleanly: {first_err}"
        ) from first_err


async def close_operation_client_async(
    client_owner: object,
    *,
    suppress_errors: bool | None = None,
) -> None:
    """Deterministically close sync and async SDK transports on the owning event loop.

    - Ensures async closure runs only on the owning loop when a loop has already been bound.
    - Never masks an actively unwinding primary exception when ``suppress_errors`` is None.
    - Lets ``asyncio.CancelledError`` propagate cleanly without leaving transports falsely marked closed.
    """
    if client_owner is None:
        return

    masking_active_exception = (
        (sys.exc_info()[1] is not None) if suppress_errors is None else suppress_errors
    )

    if isinstance(client_owner, ManagedStreamingLLM):
        try:
            await client_owner.aclose(suppress_errors=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not masking_active_exception:
                if isinstance(exc, ClientLifecycleError):
                    raise
                raise ClientLifecycleError(
                    f"Failed to asynchronously close ManagedStreamingLLM: {exc}"
                ) from exc
        return

    running_loop = asyncio.get_running_loop()
    bound_loop = _get_bound_async_loop(client_owner)

    errors: list[BaseException] = _close_sync_transport_only(
        client_owner,
        invoke_owner_close=hasattr(client_owner, "close") and not hasattr(client_owner, "aclose"),
    )

    if bound_loop is not None and bound_loop is not running_loop:
        errors.append(
            ClientLifecycleError(
                "Cannot asynchronously close SDK client bound to a different event loop."
            )
        )
    else:
        errors.extend(
            await _close_async_transport_only(
                client_owner,
                include_owner_aclose=True,
                close_sync_before_aclose=False,
            )
        )

    if _has_open_sdk_sync_transport(client_owner):
        errors.append(
            ClientLifecycleError("Synchronous SDK transport remained open after async cleanup.")
        )
    if _has_open_sdk_async_transport(client_owner):
        errors.append(
            ClientLifecycleError("Async SDK transport remained open after async cleanup.")
        )

    if errors and not masking_active_exception:
        first_err = errors[0]
        if isinstance(first_err, ClientLifecycleError):
            raise first_err
        raise ClientLifecycleError(
            f"Failed to close operation client cleanly: {first_err}"
        ) from first_err


class ManagedStreamingLLM(Runnable[Any, Any]):
    """Lifecycle wrapper closing a transient streaming LLM with independent sync/async state."""

    def __init__(self, inner: Runnable[Any, Any]) -> None:
        self._inner = inner
        self.requires_strict_provider_completion = requires_strict_provider_completion(inner)
        self._sync_lock = threading.Lock()
        self._sync_closed = False
        self._async_lock: asyncio.Lock | None = None
        self._async_lock_loop: asyncio.AbstractEventLoop | None = None
        self._async_closed = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _get_async_lock(self, loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
        with self._sync_lock:
            if self._async_lock is None or self._async_lock_loop is not loop:
                self._async_lock = asyncio.Lock()
                self._async_lock_loop = loop
            return self._async_lock

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        if config is None and not kwargs:
            return self._inner.invoke(input)
        return self._inner.invoke(input, config=config, **kwargs)

    async def astream(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        stream_iter = (
            self._inner.astream(input)
            if config is None and not kwargs
            else self._inner.astream(input, config=config, **kwargs)
        )
        try:
            async for chunk in stream_iter:
                yield chunk
        finally:
            try:
                iter_aclose = getattr(stream_iter, "aclose", None)
                if callable(iter_aclose):
                    await iter_aclose()
            except Exception:
                pass
            await self.aclose(suppress_errors=sys.exc_info()[1] is not None)

    async def aclose(self, *, suppress_errors: bool | None = None) -> None:
        """Deterministically close async and sync transports on the owning loop."""
        masking_active_exception = (
            (sys.exc_info()[1] is not None) if suppress_errors is None else suppress_errors
        )
        running_loop = asyncio.get_running_loop()
        async_lock = self._get_async_lock(running_loop)
        async with async_lock:
            if (
                self._async_closed
                and not _has_open_sdk_async_transport(self._inner)
                and self._sync_closed
                and not _has_open_sdk_sync_transport(self._inner)
            ):
                return

            bound_loop = _get_bound_async_loop(self._inner)
            errors: list[BaseException] = []

            if not self._sync_closed or _has_open_sdk_sync_transport(self._inner):
                sync_errs = _close_sync_transport_only(
                    self._inner,
                    invoke_owner_close=hasattr(self._inner, "close")
                    and not hasattr(self._inner, "aclose"),
                )
                errors.extend(sync_errs)
                if not sync_errs and not _has_open_sdk_sync_transport(self._inner):
                    self._sync_closed = True

            if bound_loop is not None and bound_loop is not running_loop:
                errors.append(
                    ClientLifecycleError(
                        "Cannot asynchronously close ManagedStreamingLLM bound to a different event loop."
                    )
                )
            elif not self._async_closed or _has_open_sdk_async_transport(self._inner):
                async_errs = await _close_async_transport_only(
                    self._inner,
                    include_owner_aclose=True,
                    close_sync_before_aclose=False,
                )
                errors.extend(async_errs)
                if not _has_open_sdk_sync_transport(self._inner) and hasattr(self._inner, "aclose"):
                    self._sync_closed = True
                if not async_errs and not _has_open_sdk_async_transport(self._inner):
                    self._async_closed = True

            if _has_open_sdk_sync_transport(self._inner):
                self._sync_closed = False
                errors.append(
                    ClientLifecycleError("Synchronous SDK transport remained open after ManagedStreamingLLM.aclose().")
                )
            if _has_open_sdk_async_transport(self._inner):
                self._async_closed = False
                errors.append(
                    ClientLifecycleError("Async SDK transport remained open after ManagedStreamingLLM.aclose().")
                )

            if errors and not masking_active_exception:
                first_err = errors[0]
                if isinstance(first_err, ClientLifecycleError):
                    raise first_err
                raise ClientLifecycleError(
                    f"Failed to close ManagedStreamingLLM cleanly: {first_err}"
                ) from first_err

    def close(self, *, suppress_errors: bool | None = None) -> None:
        """Close the synchronous transport without preventing subsequent async closure via .aclose()."""
        masking_active_exception = (
            (sys.exc_info()[1] is not None) if suppress_errors is None else suppress_errors
        )
        errors: list[BaseException] = []
        with self._sync_lock:
            if not self._sync_closed or _has_open_sdk_sync_transport(self._inner):
                sync_errs = _close_sync_transport_only(
                    self._inner,
                    invoke_owner_close=True,
                )
                errors.extend(sync_errs)
                if not sync_errs and not _has_open_sdk_sync_transport(self._inner):
                    self._sync_closed = True

            if not self._async_closed and _has_open_sdk_async_transport(self._inner):
                bound_loop = _get_bound_async_loop(self._inner)
                try:
                    running_loop = asyncio.get_running_loop()
                except RuntimeError:
                    running_loop = None

                if running_loop is None and bound_loop is None:
                    try:
                        async_errs = asyncio.run(
                            _close_async_transport_only(
                                self._inner,
                                include_owner_aclose=True,
                                close_sync_before_aclose=False,
                            )
                        )
                        errors.extend(async_errs)
                        if not async_errs and not _has_open_sdk_async_transport(self._inner):
                            self._async_closed = True
                    except Exception as exc:
                        errors.append(exc)

        if errors and not masking_active_exception:
            first_err = errors[0]
            if isinstance(first_err, ClientLifecycleError):
                raise first_err
            raise ClientLifecycleError(
                f"Failed to close ManagedStreamingLLM synchronously: {first_err}"
            ) from first_err


def requires_strict_provider_completion(llm: Any) -> bool:
    """Return True when the LLM must emit explicit provider completion confirmation."""
    return isinstance(llm, ChatGoogleGenerativeAI) or (
        getattr(llm, "requires_strict_provider_completion", False) is True
    )


@dataclass
class StreamCompletionTracker:
    """Track and validate provider completion metadata across chunks or sync responses.

    Missing-metadata policy:
    - When ``strict_completion=True`` (production ``ChatGoogleGenerativeAI`` or
      ``requires_strict_provider_completion=True``) or Google provider metadata is
      observed (``model_provider == "google_genai"``, Google candidate metadata keys,
      or ``FINISH_REASON_UNSPECIFIED``), ``finalize()`` requires explicit
      ``finish_reason == "STOP"`` and raises ``ProviderCompletionError`` with
      ``code="provider_error"`` if the stream/response ended without it.
    - Legacy deterministic mocks (``FakeListChatModel``, ``FakeListLLM``, plain
      ``str`` or ``AIMessageChunk`` without provider metadata and with
      ``strict_completion=False``) proceed directly to non-empty response
      validation without a bypass flag.
    """

    saw_provider_metadata: bool = False
    saw_finish_reason: bool = False
    terminal_finish_reason: str | None = None
    abnormal_error: ProviderCompletionError | None = None
    strict_completion: bool = False

    def _latch_error(
        self,
        message: str,
        *,
        code: str,
        finish_reason: str | None = None,
    ) -> ProviderCompletionError:
        error = ProviderCompletionError(
            message,
            code=code,
            finish_reason=finish_reason,
        )
        self.abnormal_error = error
        return error

    def _validate_response_metadata(self, response_metadata: Mapping[str, Any]) -> None:
        if response_metadata.get("model_provider") == "google_genai" or any(
            key in response_metadata and response_metadata[key] is not None
            for key in _GOOGLE_PROVIDER_METADATA_KEYS
        ):
            self.saw_provider_metadata = True

        prompt_feedback = response_metadata.get("prompt_feedback")
        if isinstance(prompt_feedback, Mapping) and prompt_feedback.get("block_reason"):
            raw_block_reason = prompt_feedback.get("block_reason")
            block_reason = str(getattr(raw_block_reason, "name", raw_block_reason)).strip()
            if block_reason:
                raise self._latch_error(
                    "The response was blocked by provider safety or content policies.",
                    code="response_blocked",
                    finish_reason=block_reason,
                )

        norm_fr = _normalize_finish_reason(response_metadata.get("finish_reason"))
        if not norm_fr:
            return

        if norm_fr in _INCONCLUSIVE_FINISH_REASONS:
            self.saw_provider_metadata = True
            return

        if norm_fr in _TRUNCATED_FINISH_REASONS:
            raise self._latch_error(
                "The answer reached the model output limit and could not be completed. Please try a narrower question.",
                code="response_truncated",
                finish_reason=norm_fr,
            )
        if norm_fr in _BLOCKED_FINISH_REASONS or norm_fr.startswith("IMAGE_"):
            raise self._latch_error(
                "The response was blocked by provider safety or content policies.",
                code="response_blocked",
                finish_reason=norm_fr,
            )
        if norm_fr not in _VALID_FINISH_REASONS:
            raise self._latch_error(
                "The model terminated generation before completing a valid answer. Please try again.",
                code="provider_error",
                finish_reason=norm_fr,
            )
        self.saw_finish_reason = True
        self.terminal_finish_reason = norm_fr

    def process_chunk(self, chunk: Any) -> str:
        """Validate provider completion metadata on a chunk before returning its text delta."""
        if self.abnormal_error is not None:
            raise self.abnormal_error

        prior_terminal_stop = self.terminal_finish_reason == "STOP"
        response_metadata = getattr(chunk, "response_metadata", None)
        if isinstance(response_metadata, Mapping):
            self._validate_response_metadata(response_metadata)

        if self.abnormal_error is not None:
            raise self.abnormal_error

        delta = extract_stream_chunk_text(chunk)
        if prior_terminal_stop and delta != "":
            raise self._latch_error(
                "The model emitted inconsistent post-completion content. Please try again.",
                code="provider_error",
                finish_reason="STOP",
            )
        return delta

    def finalize(self, full_answer: str) -> str:
        """Enforce completion confirmation and non-empty answer after stream/call ends."""
        if self.abnormal_error is not None:
            raise self.abnormal_error
        if (self.strict_completion or self.saw_provider_metadata) and not self.saw_finish_reason:
            raise ProviderCompletionError(
                "The model stream ended without provider completion confirmation. Please try again.",
                code="provider_error",
            )
        if not isinstance(full_answer, str) or not full_answer.strip():
            raise EmptyLLMResponseError(
                "Gemini returned an empty response. Please try asking again."
            )
        return full_answer


def validate_completion_result(
    raw_result: Any,
    *,
    strict_completion: bool = False,
) -> Any:
    """Validate provider completion metadata and non-empty text for a synchronous LLM output."""
    tracker = StreamCompletionTracker(strict_completion=strict_completion)
    extracted = tracker.process_chunk(raw_result)
    text = raw_result if isinstance(raw_result, str) else extracted
    tracker.finalize(text)
    return raw_result


@dataclass(frozen=True)
class PreparedChatStream:
    """Pre-retrieved prompt payload and metadata for incremental chat streaming."""

    video_id: str | None
    cleaned_question: str
    sources: tuple[RetrievedSource, ...]
    prompt_value: Any
    llm: Runnable = field(repr=False)
    history_turns_used: int
    is_conversational: bool
    secrets: tuple[str, ...] = field(repr=False)
    strict_completion: bool = field(default=False)


def format_docs(retrieved_docs: Sequence[Document]) -> str:
    """Format retrieved documents into a newline-delimited context string."""
    context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
    return context_text


def format_prompt_context(retrieved_docs: Sequence[Document]) -> str:
    """Format retrieved documents for prompt injection safety without mutating source docs."""
    return "\n\n".join(
        escape_conversation_delimiters(doc.page_content) for doc in retrieved_docs
    )


def _extract_content_text(content: Any) -> str:
    """Extract plain text from a string or sequence of LangChain content blocks."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") in (None, "text"):
                    text_val = item.get("text")
                    if isinstance(text_val, str):
                        parts.append(text_val)
        return "".join(parts)
    return ""


def extract_stream_chunk_text(chunk: Any) -> str:
    """Extract incremental text from an LLM stream chunk, ignoring thinking/non-text blocks."""
    if chunk is None:
        return ""
    if isinstance(chunk, str):
        return chunk
    return _extract_content_text(getattr(chunk, "content", None))


def _build_escaped_prompt_step(prompt: PromptTemplate) -> Runnable:
    """Format a prompt template after escaping XML delimiter tags in the question."""

    def _format(prompt_inputs: Mapping[str, Any]) -> Any:
        sanitized = dict(prompt_inputs)
        raw_question = sanitized.get("question")
        if isinstance(raw_question, str):
            sanitized["question"] = escape_conversation_delimiters(raw_question)
        return prompt.invoke(sanitized)

    return RunnableLambda(_format)


_ORIG_CHAT_GOOGLE_GENAI = ChatGoogleGenerativeAI
_DEVELOPER_API_HOST = "generativelanguage.googleapis.com"


def _assert_developer_api_llm_client(
    llm: object,
    *,
    expected_api_key: str | None,
) -> None:
    """Fail closed unless llm targets Gemini Developer API with the selected key."""
    use_vertexai = getattr(llm, "_use_vertexai", None)
    client = getattr(llm, "client", None)
    api_client = getattr(client, "_api_client", None)
    http_options = getattr(api_client, "_http_options", None)
    base_url = getattr(http_options, "base_url", None)
    parsed = urlsplit(str(base_url or ""))
    headers = getattr(http_options, "headers", None) or {}
    raw_expected = (
        expected_api_key
        if expected_api_key is not None
        else (
            llm.google_api_key.get_secret_value()  # type: ignore[attr-defined]
            if isinstance(getattr(llm, "google_api_key", None), SecretStr)
            else ""
        )
    )
    expected = raw_expected.strip() if isinstance(raw_expected, str) else ""
    valid = (
        use_vertexai is False
        and api_client is not None
        and getattr(api_client, "vertexai", None) is False
        and parsed.scheme == "https"
        and parsed.hostname == _DEVELOPER_API_HOST
        and parsed.port in (None, 443)
        and bool(expected)
        and getattr(api_client, "api_key", None) == expected
        and headers.get("x-goog-api-key") == expected
    )
    if not valid:
        close_operation_client_sync(llm, suppress_errors=True)
        raise ConfigurationError(
            "Failed to establish Gemini Developer API backend safely for LLM generation."
        )


class _DeveloperApiChatGoogleGenerativeAI(ChatGoogleGenerativeAI):
    """Forces vertexai=False directly on google.genai.Client without mutating os.environ."""

    @model_validator(mode="after")
    def validate_environment(self) -> Self:
        if "temperature" not in self.model_fields_set and _is_gemini_3_or_later(
            self.model
        ):
            self.temperature = None

        if self.temperature is not None and not 0 <= self.temperature <= 2.0:
            raise ValueError("temperature must be in the range [0.0, 2.0]")
        if self.top_p is not None and not 0 <= self.top_p <= 1:
            raise ValueError("top_p must be in the range [0.0, 1.0]")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if (
            self.frequency_penalty is not None
            and not -2.0 <= self.frequency_penalty <= 2.0
        ):
            raise ValueError("frequency_penalty must be in the range [-2.0, 2.0]")
        if (
            self.presence_penalty is not None
            and not -2.0 <= self.presence_penalty <= 2.0
        ):
            raise ValueError("presence_penalty must be in the range [-2.0, 2.0]")

        additional_headers = self.additional_headers or {}
        self.default_metadata = tuple(additional_headers.items())

        _, user_agent = get_user_agent("ChatGoogleGenerativeAI")
        headers = {"user-agent": user_agent, **additional_headers}

        google_api_key: str | None = None
        if not self.credentials:
            if isinstance(self.google_api_key, SecretStr):
                google_api_key = self.google_api_key.get_secret_value()
            else:
                google_api_key = self.google_api_key

        if not google_api_key or not google_api_key.strip():
            raise ValueError(
                "API key required for Gemini Developer API. Provide api_key "
                "parameter or set GOOGLE_API_KEY/GEMINI_API_KEY environment variable."
            )

        base_url = self.base_url
        if isinstance(self.base_url, dict):
            if keys := list(self.base_url.keys()):
                if "api_endpoint" in keys and len(keys) == 1:
                    base_url = self.base_url["api_endpoint"]
                elif "api_endpoint" in keys and len(keys) > 1:
                    raise ValueError(
                        "When providing base_url as a dict, it can only contain the "
                        f"api_endpoint key. Extra keys found: {[k for k in keys if k != 'api_endpoint']}"
                    )
                else:
                    raise ValueError(
                        "When providing base_url as a dict, it must only contain the api_endpoint key."
                    )
            else:
                raise ValueError(
                    "base_url must be a string or a dict containing the api_endpoint key."
                )

        http_options = HttpOptions(
            base_url=cast("str", base_url),
            api_version=self.api_version,
            headers=headers,
            client_args=self.client_args,
            async_client_args=self.client_args,
        )
        # Pass vertexai=False to google.genai.Client because langchain-google-genai omits it
        # and lets GOOGLE_GENAI_USE_VERTEXAI/ENTERPRISE switch backends and invoke ADC discovery.
        self.client = GenAIClient(
            vertexai=False,
            api_key=google_api_key,
            http_options=http_options,
        )
        self._client_cleanup = _ClientCleanup(self.client)
        return self


def create_llm(
    model: str = LLM_MODEL,
    temperature: float = LLM_TEMPERATURE,
    api_key: str | None = None,
    timeout: float = REQUEST_TIMEOUT,
    max_retries: int = MAX_RETRIES,
) -> ChatGoogleGenerativeAI:
    """Initialize the Google Gemini chat model on the Gemini Developer API backend."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite number greater than 0.")
    if isinstance(max_retries, bool) or max_retries < 1:
        raise ValueError("max_retries must be at least 1.")
    if api_key is not None and not api_key.strip():
        raise ValueError("API key required for Gemini Developer API.")

    if ChatGoogleGenerativeAI is not _ORIG_CHAT_GOOGLE_GENAI:
        if api_key is not None:
            return ChatGoogleGenerativeAI(
                model=model,
                temperature=temperature,
                api_key=SecretStr(api_key),
                timeout=float(timeout),
                max_retries=max_retries,
            )
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            timeout=float(timeout),
            max_retries=max_retries,
        )

    if api_key is not None:
        llm = _DeveloperApiChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            api_key=SecretStr(api_key),
            vertexai=False,
            timeout=float(timeout),
            max_retries=max_retries,
        )
    else:
        llm = _DeveloperApiChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            vertexai=False,
            timeout=float(timeout),
            max_retries=max_retries,
        )
    _assert_developer_api_llm_client(llm, expected_api_key=api_key)
    return llm


def _validate_non_empty_answer(answer: str) -> str:
    if not isinstance(answer, str) or not answer.strip():
        raise EmptyLLMResponseError(
            "Gemini returned an empty response. Please try asking again."
        )
    return answer


def _build_qa_runtime_helpers(
    retriever: Runnable,
    llm: Runnable,
) -> tuple[
    Callable[[str], Any],
    Callable[[Sequence[Document]], str],
    Callable[[Any], Any],
]:
    """Create shared safe retrieval, sink-capturing doc formatting, and safe LLM callables."""
    secrets = extract_secret_values(
        getattr(llm, "google_api_key", None),
        getattr(llm, "api_key", None),
    )

    def _retrieve_safely(query: str) -> Any:
        try:
            return retriever.invoke(query)
        except GeminiAPIError:
            raise
        except GEMINI_API_EXCEPTIONS as exc:
            raise to_gemini_api_error(exc, "retrieval", secrets) from exc

    def _capture_and_format_docs(retrieved_docs: Sequence[Document]) -> str:
        docs_list = list(retrieved_docs)
        sink = _RETRIEVED_DOCS_SINK.get()
        if sink is not None:
            sink.clear()
            sink.extend(docs_list)
        return format_prompt_context(docs_list)

    def _invoke_llm_safely(prompt_input: Any) -> Any:
        try:
            result = llm.invoke(prompt_input)
        except GeminiAPIError:
            raise
        except GEMINI_API_EXCEPTIONS as exc:
            raise to_gemini_api_error(exc, "chat generation", secrets) from exc
        return validate_completion_result(
            result,
            strict_completion=requires_strict_provider_completion(llm),
        )

    return _retrieve_safely, _capture_and_format_docs, _invoke_llm_safely


def create_qa_chain(
    retriever: Runnable,
    prompt: PromptTemplate | None = None,
    llm: Runnable | None = None,
) -> Runnable:
    """Assemble the LCEL RAG chain: parallel_chain | escape | prompt | llm | parser."""
    qa_prompt = prompt if prompt is not None else create_qa_prompt()
    qa_llm = llm if llm is not None else create_llm()
    _retrieve_safely, _capture_and_format_docs, _invoke_llm_safely = _build_qa_runtime_helpers(
        retriever=retriever,
        llm=qa_llm,
    )

    parallel_chain = RunnableParallel(
        {
            "context": RunnableLambda(_retrieve_safely) | RunnableLambda(_capture_and_format_docs),
            "question": RunnablePassthrough(),
        }
    )
    parser = StrOutputParser()
    main_chain = (
        parallel_chain
        | _build_escaped_prompt_step(qa_prompt)
        | RunnableLambda(_invoke_llm_safely)
        | parser
        | RunnableLambda(_validate_non_empty_answer)
    )
    return main_chain


def create_conversational_qa_chain(
    retriever: Runnable,
    prompt: PromptTemplate | None = None,
    llm: Runnable | None = None,
) -> Runnable[dict[str, str], str]:
    """Assemble the single-retrieval LCEL conversational RAG chain."""
    conv_prompt = prompt if prompt is not None else create_conversational_qa_prompt()
    qa_llm = llm if llm is not None else create_llm()
    _retrieve_safely, _capture_and_format_docs, _invoke_llm_safely = _build_qa_runtime_helpers(
        retriever=retriever,
        llm=qa_llm,
    )

    parallel_chain = RunnableParallel(
        {
            "context": (
                RunnableLambda(itemgetter("retrieval_query"))
                | RunnableLambda(_retrieve_safely)
                | RunnableLambda(_capture_and_format_docs)
            ),
            "question": RunnableLambda(itemgetter("question")),
            "conversation_history": RunnableLambda(itemgetter("conversation_history")),
        }
    )
    parser = StrOutputParser()
    main_chain: Runnable[dict[str, str], str] = (
        parallel_chain
        | _build_escaped_prompt_step(conv_prompt)
        | RunnableLambda(_invoke_llm_safely)
        | parser
        | RunnableLambda(_validate_non_empty_answer)
    )
    return main_chain


def _build_grounded_answer(
    raw_answer: Any,
    captured_docs: Sequence[Document],
    default_video_id: str | None,
) -> GroundedAnswer:
    answer = str(raw_answer)
    sources = build_retrieved_sources(captured_docs, default_video_id=default_video_id)
    return GroundedAnswer(
        answer=answer,
        sources=sources,
        source_basis="retrieved_context",
        is_abstention=detect_answer_abstention(answer),
    )


def _invoke_chain_with_sources(
    chain: Runnable[Any, str],
    chain_input: Any,
    *,
    default_video_id: str | None = None,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> GroundedAnswer:
    captured_docs: list[Document] = []
    token = _RETRIEVED_DOCS_SINK.set(captured_docs)
    try:
        if config is None and not kwargs:
            raw_answer = chain.invoke(chain_input)
        else:
            raw_answer = chain.invoke(chain_input, config=config, **kwargs)
    finally:
        _RETRIEVED_DOCS_SINK.reset(token)

    effective_video_id = (
        default_video_id
        if default_video_id is not None
        else getattr(chain, "video_id", None)
    )
    return _build_grounded_answer(raw_answer, captured_docs, effective_video_id)


async def _ainvoke_chain_with_sources(
    chain: Runnable[Any, str],
    chain_input: Any,
    *,
    default_video_id: str | None = None,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> GroundedAnswer:
    captured_docs: list[Document] = []
    token = _RETRIEVED_DOCS_SINK.set(captured_docs)
    try:
        if config is None and not kwargs:
            raw_answer = await chain.ainvoke(chain_input)
        else:
            raw_answer = await chain.ainvoke(chain_input, config=config, **kwargs)
    finally:
        _RETRIEVED_DOCS_SINK.reset(token)

    effective_video_id = (
        default_video_id
        if default_video_id is not None
        else getattr(chain, "video_id", None)
    )
    return _build_grounded_answer(raw_answer, captured_docs, effective_video_id)


def invoke_qa_chain_with_sources(
    qa_chain: Runnable[str, str],
    question: str,
    *,
    default_video_id: str | None = None,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> GroundedAnswer:
    """Invoke a QA chain once and pair the answer with structured retrieved source references."""
    return _invoke_chain_with_sources(
        qa_chain,
        question,
        default_video_id=default_video_id,
        config=config,
        **kwargs,
    )


async def ainvoke_qa_chain_with_sources(
    qa_chain: Runnable[str, str],
    question: str,
    *,
    default_video_id: str | None = None,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> GroundedAnswer:
    """Asynchronously invoke a QA chain once and pair the answer with retrieved sources."""
    return await _ainvoke_chain_with_sources(
        qa_chain,
        question,
        default_video_id=default_video_id,
        config=config,
        **kwargs,
    )


def invoke_conversational_qa_chain_with_sources(
    conversational_qa_chain: Runnable[dict[str, str], str],
    chain_input: Mapping[str, str],
    *,
    default_video_id: str | None = None,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> GroundedAnswer:
    """Invoke a conversational QA chain once and pair the answer with retrieved sources."""
    return _invoke_chain_with_sources(
        conversational_qa_chain,
        dict(chain_input),
        default_video_id=default_video_id,
        config=config,
        **kwargs,
    )


async def ainvoke_conversational_qa_chain_with_sources(
    conversational_qa_chain: Runnable[dict[str, str], str],
    chain_input: Mapping[str, str],
    *,
    default_video_id: str | None = None,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> GroundedAnswer:
    """Asynchronously invoke a conversational QA chain once and pair the answer with retrieved sources."""
    return await _ainvoke_chain_with_sources(
        conversational_qa_chain,
        dict(chain_input),
        default_video_id=default_video_id,
        config=config,
        **kwargs,
    )


def _format_grounded_prompt_value(
    retrieved_docs: Sequence[Document],
    *,
    question: str,
    qa_prompt: PromptTemplate,
    conv_prompt: PromptTemplate,
    conversation_history: str | None,
) -> Any:
    escaped_context = format_prompt_context(retrieved_docs)
    escaped_question = escape_conversation_delimiters(question)
    if conversation_history is None:
        return qa_prompt.invoke(
            {
                "context": escaped_context,
                "question": escaped_question,
            }
        )
    return conv_prompt.invoke(
        {
            "conversation_history": conversation_history,
            "context": escaped_context,
            "question": escaped_question,
        }
    )


def execute_grounded_qa_with_docs(
    retrieved_docs: Sequence[Document],
    *,
    question: str,
    qa_prompt: PromptTemplate,
    conv_prompt: PromptTemplate,
    llm: Runnable[Any, Any],
    default_video_id: str | None = None,
    conversation_history: str | None = None,
    before_llm_dispatch: Callable[[], None] | None = None,
    extra_secrets: Sequence[str] = (),
) -> GroundedAnswer:
    """Format prompt from retrieved docs, run explicit LLM with completion/empty checks, return GroundedAnswer."""
    docs_list = list(retrieved_docs)
    secrets = tuple(
        dict.fromkeys(
            (
                *extra_secrets,
                *extract_secret_values(
                    getattr(llm, "google_api_key", None),
                    getattr(llm, "api_key", None),
                ),
            )
        )
    )
    prompt_value = _format_grounded_prompt_value(
        docs_list,
        question=question,
        qa_prompt=qa_prompt,
        conv_prompt=conv_prompt,
        conversation_history=conversation_history,
    )
    if before_llm_dispatch is not None:
        before_llm_dispatch()
    try:
        raw_result = llm.invoke(prompt_value)
    except GeminiAPIError:
        raise
    except GEMINI_API_EXCEPTIONS as exc:
        raise to_gemini_api_error(exc, "chat generation", secrets) from exc

    validated = validate_completion_result(
        raw_result,
        strict_completion=requires_strict_provider_completion(llm),
    )
    parsed_text = StrOutputParser().invoke(validated)
    answer = _validate_non_empty_answer(parsed_text)
    return _build_grounded_answer(answer, docs_list, default_video_id)


async def aexecute_grounded_qa_with_docs(
    retrieved_docs: Sequence[Document],
    *,
    question: str,
    qa_prompt: PromptTemplate,
    conv_prompt: PromptTemplate,
    llm: Runnable[Any, Any],
    default_video_id: str | None = None,
    conversation_history: str | None = None,
) -> GroundedAnswer:
    """Async counterpart of ``execute_grounded_qa_with_docs`` using explicit operation-local LLM."""
    docs_list = list(retrieved_docs)
    secrets = extract_secret_values(
        getattr(llm, "google_api_key", None),
        getattr(llm, "api_key", None),
    )
    prompt_value = _format_grounded_prompt_value(
        docs_list,
        question=question,
        qa_prompt=qa_prompt,
        conv_prompt=conv_prompt,
        conversation_history=conversation_history,
    )
    try:
        raw_result = await llm.ainvoke(prompt_value)
    except GeminiAPIError:
        raise
    except GEMINI_API_EXCEPTIONS as exc:
        raise to_gemini_api_error(exc, "chat generation", secrets) from exc

    validated = validate_completion_result(
        raw_result,
        strict_completion=requires_strict_provider_completion(llm),
    )
    parsed_text = await StrOutputParser().ainvoke(validated)
    answer = _validate_non_empty_answer(parsed_text)
    return _build_grounded_answer(answer, docs_list, default_video_id)


def build_prepared_chat_stream_from_docs(
    retrieved_docs: Sequence[Document],
    *,
    video_id: str | None,
    cleaned_question: str,
    qa_prompt: PromptTemplate,
    conv_prompt: PromptTemplate,
    llm: Runnable[Any, Any],
    history_turns_used: int,
    conversation_history: str | None = None,
    extra_secrets: Sequence[str] = (),
    close_llm_on_stream_end: bool = False,
) -> PreparedChatStream:
    """Assemble ``PreparedChatStream`` from retrieved docs and an explicit operation-local LLM."""
    docs_list = list(retrieved_docs)
    sources = tuple(build_retrieved_sources(docs_list, default_video_id=video_id))
    prompt_value = _format_grounded_prompt_value(
        docs_list,
        question=cleaned_question,
        qa_prompt=qa_prompt,
        conv_prompt=conv_prompt,
        conversation_history=conversation_history,
    )
    llm_secrets = extract_secret_values(
        getattr(llm, "google_api_key", None),
        getattr(llm, "api_key", None),
    )
    merged_secrets = tuple(dict.fromkeys((*extra_secrets, *llm_secrets)))
    strict = requires_strict_provider_completion(llm)
    stream_llm: Runnable[Any, Any] = ManagedStreamingLLM(llm) if close_llm_on_stream_end else llm
    return PreparedChatStream(
        video_id=video_id,
        cleaned_question=cleaned_question,
        sources=sources,
        prompt_value=prompt_value,
        llm=stream_llm,
        history_turns_used=history_turns_used,
        is_conversational=conversation_history is not None,
        secrets=merged_secrets,
        strict_completion=strict,
    )
