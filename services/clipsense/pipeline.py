"""End-to-end RAG pipeline orchestration for ClipSense."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
import inspect
import math
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda

from services.clipsense.config import (
    ConfigurationError,
    RuntimeSettings,
    SUMMARY_MAX_CHARS,
    SUMMARY_SAMPLE_WINDOW_CHARS,
    Settings,
    load_config,
)
from services.clipsense.conversation import (
    ChatTurn,
    build_conversational_retrieval_query,
    escape_conversation_delimiters,
    format_conversation_history,
    normalize_chat_history,
    normalize_question,
)
from services.clipsense.embeddings import create_embeddings
from services.clipsense.errors import (
    GEMINI_API_EXCEPTIONS,
    GeminiAPIError,
    extract_secret_values,
    redact_secrets,
    to_gemini_api_error,
)
from services.clipsense.prompts import (
    AUTO_SUMMARY_INSTRUCTION,
    create_conversational_qa_prompt,
    create_qa_prompt,
    create_summary_prompt,
)
from services.clipsense.qa_chain import (
    MissingPipelineDependencyError,
    PreparedChatStream,
    aexecute_grounded_qa_with_docs,
    ainvoke_conversational_qa_chain_with_sources,
    ainvoke_qa_chain_with_sources,
    build_prepared_chat_stream_from_docs,
    close_operation_client_sync,
    create_conversational_qa_chain,
    create_llm,
    create_qa_chain,
    execute_grounded_qa_with_docs,
    format_prompt_context,
    invoke_conversational_qa_chain_with_sources,
    invoke_qa_chain_with_sources,
    requires_strict_provider_completion,
)
from services.clipsense.retriever import RetrievalConfig, create_retriever, retrieve_with_embeddings
from services.clipsense.summarization import (
    SummaryCoverage,
    _validate_non_empty_summary,
    build_summary_chain_with_coverage,
    escape_transcript_delimiters,
    prepare_summary_transcript,
)
from services.clipsense.text_processing import split_transcript
from services.clipsense.timestamp_grounding import (
    GroundedAnswer,
    attach_timestamp_metadata,
    build_retrieved_sources,
    is_valid_timestamp_segment,
    join_transcript_segments,
)
import services.clipsense.transcript as transcript_module
from services.clipsense.transcript import (
    FetchedTranscriptData,
    TranscriptAvailabilityStatus,
    TranscriptLimitExceededError,
    TranscriptSegment,
    fetch_transcript,
    fetch_transcript_segments,
    fetch_transcript_with_metadata,
)
from services.clipsense.url_utils import extract_video_id
from services.clipsense.vector_store import (
    create_vector_store,
    detach_vector_store_embeddings,
    embed_query_vector,
)

_DEFAULT_FETCH_TRANSCRIPT = fetch_transcript
_DEFAULT_FETCH_TRANSCRIPT_SEGMENTS = fetch_transcript_segments
_DEFAULT_FETCH_TRANSCRIPT_WITH_METADATA = fetch_transcript_with_metadata


@dataclass(frozen=True)
class RetainedTranscript:
    """Compact immutable transcript payload retained from the ingestion fetch."""

    video_id: str
    transcript_status: TranscriptAvailabilityStatus
    segments: tuple[TranscriptSegment, ...] = field(default=(), repr=False)
    fallback_text: str | None = field(default=None, repr=False)
    language: str | None = None
    language_code: str | None = None
    is_generated: bool | None = None
    transcript_end_seconds: float | None = None

    @property
    def total_segments(self) -> int:
        if self.segments:
            return len(self.segments)
        return 1 if isinstance(self.fallback_text, str) and self.fallback_text.strip() else 0


def build_retained_transcript(
    *,
    video_id: str,
    segments: Sequence[TranscriptSegment] | None = None,
    fallback_text: str | None = None,
    language: str | None = None,
    language_code: str | None = None,
    is_generated: bool | None = None,
) -> RetainedTranscript:
    """Build a compact transcript payload without fabricating timing or duplicating text."""
    clean_language = language.strip() if isinstance(language, str) and language.strip() else None
    clean_code = (
        language_code.strip() if isinstance(language_code, str) and language_code.strip() else None
    )
    clean_generated = is_generated if isinstance(is_generated, bool) else None

    if segments is not None:
        seg_tuple = segments if isinstance(segments, tuple) else tuple(segments)
        if seg_tuple and any(seg.text.strip() for seg in seg_tuple):
            valid_ends = [
                float(seg.end)
                for seg in seg_tuple
                if is_valid_timestamp_segment(seg) and math.isfinite(float(seg.end))
            ]
            has_valid_timestamps = len(valid_ends) > 0 and all(
                is_valid_timestamp_segment(seg) for seg in seg_tuple
            )
            status: TranscriptAvailabilityStatus = (
                "timestamped" if has_valid_timestamps else "text_only"
            )
            end_seconds = max(valid_ends) if has_valid_timestamps else None
            return RetainedTranscript(
                video_id=video_id,
                transcript_status=status,
                segments=seg_tuple,
                fallback_text=None,
                language=clean_language,
                language_code=clean_code,
                is_generated=clean_generated,
                transcript_end_seconds=end_seconds,
            )

    cleaned_fallback = fallback_text.strip() if isinstance(fallback_text, str) and fallback_text.strip() else None
    if cleaned_fallback is not None:
        return RetainedTranscript(
            video_id=video_id,
            transcript_status="text_only",
            segments=(),
            fallback_text=cleaned_fallback,
            language=clean_language,
            language_code=clean_code,
            is_generated=clean_generated,
            transcript_end_seconds=None,
        )

    return RetainedTranscript(
        video_id=video_id,
        transcript_status="unavailable",
        segments=(),
        fallback_text=None,
        language=clean_language,
        language_code=clean_code,
        is_generated=clean_generated,
        transcript_end_seconds=None,
    )


def _raise_released_summary_error(_instruction: str) -> str:
    raise RuntimeError("Summary resources have been released.")


_RELEASED_SUMMARY_CHAIN: Runnable[str, str] = RunnableLambda(_raise_released_summary_error)


@dataclass(frozen=True)
class PreparedSummaryContext:
    """Credential-free prepared transcript and coverage payload for one-shot summarization."""

    summary_prompt: ChatPromptTemplate
    coverage_notice: str
    escaped_transcript: str = field(repr=False)
    coverage: SummaryCoverage


def prepare_summary_context(
    transcript: str,
    *,
    prompt: ChatPromptTemplate | None = None,
    max_chars: int = SUMMARY_MAX_CHARS,
    window_chars: int = SUMMARY_SAMPLE_WINDOW_CHARS,
) -> PreparedSummaryContext:
    """Prepare escaped transcript summary inputs and coverage metadata with zero LLM binding."""
    summary_input = prepare_summary_transcript(
        transcript=transcript,
        max_chars=max_chars,
        window_chars=window_chars,
    )
    coverage = SummaryCoverage(
        total_chars=summary_input.total_chars,
        represented_chars=summary_input.represented_chars,
        is_sampled=summary_input.is_sampled,
        window_count=summary_input.window_count,
        coverage_ratio=summary_input.coverage_ratio,
        coverage_notice=summary_input.coverage_notice,
    )
    return PreparedSummaryContext(
        summary_prompt=prompt if prompt is not None else create_summary_prompt(),
        coverage_notice=summary_input.coverage_notice,
        escaped_transcript=escape_transcript_delimiters(summary_input.text),
        coverage=coverage,
    )


class ClipSensePipeline(Runnable[str, str]):
    """Composite pipeline combining grounded FAISS retrieval and transcript-wide summarization.

    In credential-decoupled mode (used by ``build_rag_pipeline`` and
    ``build_rag_pipeline_with_stages``), the pipeline retains only the detached
    FAISS vector store, retrieval configuration, prompts, and transcript data—never
    long-lived embedding or Gemini LLM credentials. Operation-local ``embeddings``
    and ``llm`` dependencies must be supplied per operation.
    """

    def __init__(
        self,
        qa_chain: Runnable[str, str] | None = None,
        summary_chain: Runnable[str, str] | None = None,
        *,
        video_id: str | None = None,
        summary_coverage: SummaryCoverage | None = None,
        conversational_qa_chain: Runnable[dict[str, str], str] | None = None,
        retriever: Runnable | None = None,
        llm: Runnable | None = None,
        qa_prompt: PromptTemplate | None = None,
        conversational_qa_prompt: PromptTemplate | None = None,
        transcript_data: RetainedTranscript | None = None,
        vector_store: Any = None,
        retrieval_config: RetrievalConfig | None = None,
        summary_context: PreparedSummaryContext | None = None,
        credential_decoupled: bool = False,
    ) -> None:
        self.requires_operation_dependencies = bool(
            credential_decoupled or vector_store is not None
        )
        self.video_id = video_id
        self.summary_coverage = (
            summary_context.coverage
            if summary_context is not None and summary_coverage is None
            else summary_coverage
        )
        self.qa_prompt = qa_prompt if qa_prompt is not None else create_qa_prompt()
        self.conversational_qa_prompt = (
            conversational_qa_prompt
            if conversational_qa_prompt is not None
            else create_conversational_qa_prompt()
        )
        self.transcript_data = transcript_data
        self.vector_store = vector_store
        self.retrieval_config = (
            retrieval_config if retrieval_config is not None else RetrievalConfig()
        )
        self._summary_context = summary_context
        self._summary_released = False

        if self.requires_operation_dependencies:
            # Never retain ingestion-time credentials, LLMs, or closed-over chains.
            self.qa_chain = None
            self.conversational_qa_chain = None
            self.summary_chain = None
            self.llm = None
            self.retriever = retriever
        else:
            if qa_chain is None or summary_chain is None:
                raise MissingPipelineDependencyError(
                    "Legacy ClipSensePipeline initialization requires qa_chain and summary_chain."
                )
            self.qa_chain = qa_chain
            self.summary_chain = summary_chain
            self.conversational_qa_chain = conversational_qa_chain
            self.retriever = retriever
            self.llm = llm

    def _require_turn_dependencies(
        self,
        embeddings: Any,
        llm: Any,
        *,
        llm_factory: Callable[[], Runnable[Any, Any]] | None = None,
    ) -> tuple[Any, Any]:
        if embeddings is None:
            raise MissingPipelineDependencyError(
                "Explicit operation-local embeddings instance is required for Q&A."
            )
        if llm is None and not callable(llm_factory):
            raise MissingPipelineDependencyError(
                "Explicit operation-local LLM instance is required for Q&A."
            )
        return embeddings, llm

    def _retrieve_docs_for_turn(
        self,
        retrieval_query: str,
        *,
        embeddings: Any,
        before_embedding_dispatch: Callable[[], None] | None = None,
        extra_secrets: Sequence[str] = (),
    ) -> list[Document]:
        if embeddings is None:
            raise MissingPipelineDependencyError(
                "Explicit operation-local embeddings instance is required for retrieval."
            )
        if self.vector_store is not None and callable(
            getattr(self.vector_store, "similarity_search_by_vector", None)
        ):
            return retrieve_with_embeddings(
                self.vector_store,
                retrieval_query,
                embeddings=embeddings,
                config=self.retrieval_config,
                before_embedding_dispatch=before_embedding_dispatch,
                extra_secrets=extra_secrets,
            )
        if self.retriever is not None:
            # Support test doubles that mock create_vector_store as a plain dict + custom Runnable retriever
            # while still exercising explicit operation-local embeddings validation cleanly.
            embed_query_vector(
                retrieval_query,
                embeddings,
                before_embedding_dispatch=before_embedding_dispatch,
                extra_secrets=extra_secrets,
            )
            secrets = tuple(
                dict.fromkeys(
                    (
                        *extra_secrets,
                        *extract_secret_values(
                            getattr(embeddings, "google_api_key", None),
                            getattr(embeddings, "api_key", None),
                        ),
                    )
                )
            )
            try:
                return list(self.retriever.invoke(retrieval_query))
            except GeminiAPIError:
                raise
            except GEMINI_API_EXCEPTIONS as exc:
                raise to_gemini_api_error(exc, "retrieval", secrets) from exc
        raise RuntimeError("Vector store is not configured on this ClipSensePipeline.")

    def invoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        *,
        embeddings: Any = None,
        llm: Any = None,
        **kwargs: Any,
    ) -> str:
        """Answer a user question via the grounded RAG pipeline."""
        if self.requires_operation_dependencies:
            return self.invoke_with_sources(
                input,
                config=config,
                embeddings=embeddings,
                llm=llm,
                **kwargs,
            ).answer
        assert self.qa_chain is not None
        if config is None and not kwargs:
            return self.qa_chain.invoke(input)
        return self.qa_chain.invoke(input, config=config, **kwargs)

    def invoke_with_sources(
        self,
        input: str,
        config: RunnableConfig | None = None,
        *,
        embeddings: Any = None,
        llm: Any = None,
        llm_factory: Callable[[], Runnable[Any, Any]] | None = None,
        before_embedding_dispatch: Callable[[], None] | None = None,
        before_llm_dispatch: Callable[[], None] | None = None,
        extra_secrets: Sequence[str] = (),
        **kwargs: Any,
    ) -> GroundedAnswer:
        """Answer a user question in one retrieval pass and return structured source references."""
        if self.requires_operation_dependencies:
            turn_embeddings, turn_llm = self._require_turn_dependencies(
                embeddings, llm, llm_factory=llm_factory
            )
            cleaned_question = normalize_question(input)
            retrieved_docs = self._retrieve_docs_for_turn(
                cleaned_question,
                embeddings=turn_embeddings,
                before_embedding_dispatch=before_embedding_dispatch,
                extra_secrets=extra_secrets,
            )
            if turn_llm is None:
                assert callable(llm_factory)
                turn_llm = llm_factory()
            return execute_grounded_qa_with_docs(
                retrieved_docs,
                question=cleaned_question,
                qa_prompt=self.qa_prompt,
                conv_prompt=self.conversational_qa_prompt,
                llm=turn_llm,
                default_video_id=self.video_id,
                conversation_history=None,
                before_llm_dispatch=before_llm_dispatch,
                extra_secrets=extra_secrets,
            )
        assert self.qa_chain is not None
        return invoke_qa_chain_with_sources(
            self.qa_chain,
            input,
            default_video_id=self.video_id,
            config=config,
            **kwargs,
        )

    async def ainvoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        *,
        embeddings: Any = None,
        llm: Any = None,
        **kwargs: Any,
    ) -> str:
        """Asynchronously answer a user question via the grounded RAG pipeline."""
        if self.requires_operation_dependencies:
            grounded = await self.ainvoke_with_sources(
                input,
                config=config,
                embeddings=embeddings,
                llm=llm,
                **kwargs,
            )
            return grounded.answer
        assert self.qa_chain is not None
        if config is None and not kwargs:
            return await self.qa_chain.ainvoke(input)
        return await self.qa_chain.ainvoke(input, config=config, **kwargs)

    async def ainvoke_with_sources(
        self,
        input: str,
        config: RunnableConfig | None = None,
        *,
        embeddings: Any = None,
        llm: Any = None,
        **kwargs: Any,
    ) -> GroundedAnswer:
        """Asynchronously answer a question in one retrieval pass with structured sources."""
        if self.requires_operation_dependencies:
            turn_embeddings, turn_llm = self._require_turn_dependencies(embeddings, llm)
            cleaned_question = normalize_question(input)
            retrieved_docs = self._retrieve_docs_for_turn(
                cleaned_question,
                embeddings=turn_embeddings,
            )
            return await aexecute_grounded_qa_with_docs(
                retrieved_docs,
                question=cleaned_question,
                qa_prompt=self.qa_prompt,
                conv_prompt=self.conversational_qa_prompt,
                llm=turn_llm,
                default_video_id=self.video_id,
                conversation_history=None,
            )
        assert self.qa_chain is not None
        return await ainvoke_qa_chain_with_sources(
            self.qa_chain,
            input,
            default_video_id=self.video_id,
            config=config,
            **kwargs,
        )

    def _normalize_conversational_state(
        self,
        question: str,
        history: Sequence[ChatTurn | Mapping[str, Any] | object] | None,
        *,
        require_conversational_chain: bool = True,
    ) -> tuple[str, dict[str, str] | None, int]:
        cleaned_question = normalize_question(question)
        normalized_history = normalize_chat_history(history)
        if not normalized_history:
            return cleaned_question, None, 0
        if (
            not self.requires_operation_dependencies
            and require_conversational_chain
            and self.conversational_qa_chain is None
        ):
            raise RuntimeError(
                "Conversational QA chain is not configured on this ClipSensePipeline."
            )
        if (
            not self.requires_operation_dependencies
            and not require_conversational_chain
            and self.conversational_qa_chain is None
            and self.conversational_qa_prompt is None
        ):
            raise RuntimeError(
                "Conversational QA chain is not configured on this ClipSensePipeline."
            )
        retrieval_query = build_conversational_retrieval_query(
            cleaned_question,
            normalized_history,
        )
        formatted_history = format_conversation_history(normalized_history)
        return (
            cleaned_question,
            {
                "retrieval_query": retrieval_query,
                "question": cleaned_question,
                "conversation_history": formatted_history,
            },
            len(normalized_history),
        )

    def _prepare_conversational_input(
        self,
        question: str,
        history: Sequence[ChatTurn | Mapping[str, Any] | object] | None,
    ) -> tuple[str, dict[str, str] | None]:
        cleaned_question, payload, _ = self._normalize_conversational_state(
            question,
            history,
            require_conversational_chain=True,
        )
        return cleaned_question, payload

    def prepare_chat_stream(
        self,
        question: str,
        history: Sequence[ChatTurn | Mapping[str, Any] | object] | None = None,
        *,
        embeddings: Any = None,
        llm: Any = None,
        llm_factory: Callable[[], Runnable[Any, Any]] | None = None,
        before_embedding_dispatch: Callable[[], None] | None = None,
        extra_secrets: Sequence[str] = (),
        close_llm_on_stream_end: bool = False,
    ) -> PreparedChatStream:
        """Normalize input, retrieve context once with explicit embeddings, and bind operation-local LLM."""
        if self.requires_operation_dependencies:
            turn_embeddings, turn_llm = self._require_turn_dependencies(
                embeddings, llm, llm_factory=llm_factory
            )
            cleaned_question, payload, history_turns_used = self._normalize_conversational_state(
                question,
                history,
                require_conversational_chain=False,
            )
            retrieval_query = (
                payload["retrieval_query"] if payload is not None else cleaned_question
            )
            docs_list = self._retrieve_docs_for_turn(
                retrieval_query,
                embeddings=turn_embeddings,
                before_embedding_dispatch=before_embedding_dispatch,
                extra_secrets=extra_secrets,
            )
            emb_secrets = tuple(
                dict.fromkeys(
                    (
                        *extra_secrets,
                        *extract_secret_values(
                            getattr(turn_embeddings, "google_api_key", None),
                            getattr(turn_embeddings, "api_key", None),
                        ),
                    )
                )
            )
            if turn_llm is None:
                assert callable(llm_factory)
                turn_llm = llm_factory()
            return build_prepared_chat_stream_from_docs(
                docs_list,
                video_id=self.video_id,
                cleaned_question=cleaned_question,
                qa_prompt=self.qa_prompt,
                conv_prompt=self.conversational_qa_prompt,
                llm=turn_llm,
                history_turns_used=history_turns_used,
                conversation_history=(
                    payload["conversation_history"] if payload is not None else None
                ),
                extra_secrets=emb_secrets,
                close_llm_on_stream_end=close_llm_on_stream_end,
            )

        if self.retriever is None or self.llm is None:
            raise RuntimeError(
                "Streaming retrieval and LLM components are not configured on this ClipSensePipeline."
            )

        cleaned_question, payload, history_turns_used = self._normalize_conversational_state(
            question,
            history,
            require_conversational_chain=False,
        )
        is_conversational = payload is not None
        retrieval_query = payload["retrieval_query"] if payload is not None else cleaned_question
        secrets = tuple(
            extract_secret_values(
                getattr(self.llm, "google_api_key", None),
                getattr(self.llm, "api_key", None),
            )
        )

        try:
            raw_docs = self.retriever.invoke(retrieval_query)
        except GeminiAPIError:
            raise
        except GEMINI_API_EXCEPTIONS as exc:
            raise to_gemini_api_error(exc, "retrieval", secrets) from exc

        docs_list = list(raw_docs)
        sources = tuple(build_retrieved_sources(docs_list, default_video_id=self.video_id))
        escaped_context = format_prompt_context(docs_list)
        escaped_question = escape_conversation_delimiters(cleaned_question)

        if payload is None:
            active_prompt = self.qa_prompt if self.qa_prompt is not None else create_qa_prompt()
            prompt_value = active_prompt.format_prompt(
                context=escaped_context,
                question=escaped_question,
            )
        else:
            active_prompt = (
                self.conversational_qa_prompt
                if self.conversational_qa_prompt is not None
                else create_conversational_qa_prompt()
            )
            prompt_value = active_prompt.format_prompt(
                conversation_history=payload["conversation_history"],
                context=escaped_context,
                question=escaped_question,
            )

        return PreparedChatStream(
            video_id=self.video_id,
            cleaned_question=cleaned_question,
            sources=sources,
            prompt_value=prompt_value,
            llm=self.llm,
            history_turns_used=history_turns_used,
            is_conversational=is_conversational,
            secrets=secrets,
            strict_completion=requires_strict_provider_completion(self.llm),
        )

    def chat_with_sources(
        self,
        question: str,
        history: Sequence[ChatTurn | Mapping[str, Any] | object] | None = None,
        *,
        embeddings: Any = None,
        llm: Any = None,
        llm_factory: Callable[[], Runnable[Any, Any]] | None = None,
        before_embedding_dispatch: Callable[[], None] | None = None,
        before_llm_dispatch: Callable[[], None] | None = None,
        extra_secrets: Sequence[str] = (),
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> GroundedAnswer:
        """Answer a question with optional bounded conversation history in one retrieval pass."""
        if self.requires_operation_dependencies:
            turn_embeddings, turn_llm = self._require_turn_dependencies(
                embeddings, llm, llm_factory=llm_factory
            )
            cleaned_question, payload = self._prepare_conversational_input(question, history)
            retrieval_query = (
                payload["retrieval_query"] if payload is not None else cleaned_question
            )
            retrieved_docs = self._retrieve_docs_for_turn(
                retrieval_query,
                embeddings=turn_embeddings,
                before_embedding_dispatch=before_embedding_dispatch,
                extra_secrets=extra_secrets,
            )
            if turn_llm is None:
                assert callable(llm_factory)
                turn_llm = llm_factory()
            return execute_grounded_qa_with_docs(
                retrieved_docs,
                question=cleaned_question,
                qa_prompt=self.qa_prompt,
                conv_prompt=self.conversational_qa_prompt,
                llm=turn_llm,
                default_video_id=self.video_id,
                conversation_history=(
                    payload["conversation_history"] if payload is not None else None
                ),
                before_llm_dispatch=before_llm_dispatch,
                extra_secrets=extra_secrets,
            )
        cleaned_question, payload = self._prepare_conversational_input(question, history)
        if payload is None:
            return self.invoke_with_sources(cleaned_question, config=config, **kwargs)
        assert self.conversational_qa_chain is not None
        return invoke_conversational_qa_chain_with_sources(
            self.conversational_qa_chain,
            payload,
            default_video_id=self.video_id,
            config=config,
            **kwargs,
        )

    async def achat_with_sources(
        self,
        question: str,
        history: Sequence[ChatTurn | Mapping[str, Any] | object] | None = None,
        *,
        embeddings: Any = None,
        llm: Any = None,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> GroundedAnswer:
        """Asynchronously answer a question with optional bounded conversation history."""
        if self.requires_operation_dependencies:
            turn_embeddings, turn_llm = self._require_turn_dependencies(embeddings, llm)
            cleaned_question, payload = self._prepare_conversational_input(question, history)
            retrieval_query = (
                payload["retrieval_query"] if payload is not None else cleaned_question
            )
            retrieved_docs = self._retrieve_docs_for_turn(
                retrieval_query,
                embeddings=turn_embeddings,
            )
            return await aexecute_grounded_qa_with_docs(
                retrieved_docs,
                question=cleaned_question,
                qa_prompt=self.qa_prompt,
                conv_prompt=self.conversational_qa_prompt,
                llm=turn_llm,
                default_video_id=self.video_id,
                conversation_history=(
                    payload["conversation_history"] if payload is not None else None
                ),
            )
        cleaned_question, payload = self._prepare_conversational_input(question, history)
        if payload is None:
            return await self.ainvoke_with_sources(cleaned_question, config=config, **kwargs)
        assert self.conversational_qa_chain is not None
        return await ainvoke_conversational_qa_chain_with_sources(
            self.conversational_qa_chain,
            payload,
            default_video_id=self.video_id,
            config=config,
            **kwargs,
        )

    def stream(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[str]:
        """Stream a Q&A answer from legacy pre-bound pipelines."""
        if self.qa_chain is None:
            raise MissingPipelineDependencyError(
                "Decoupled pipelines require prepare_chat_stream(..., embeddings=..., llm=...) for streaming."
            )
        if config is None and not kwargs:
            yield from self.qa_chain.stream(input)
            return
        yield from self.qa_chain.stream(input, config=config, **kwargs)

    async def astream(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Asynchronously stream a Q&A answer from legacy pre-bound pipelines."""
        if self.qa_chain is None:
            raise MissingPipelineDependencyError(
                "Decoupled pipelines require prepare_chat_stream(..., embeddings=..., llm=...) for streaming."
            )
        stream_iter = (
            self.qa_chain.astream(input)
            if config is None and not kwargs
            else self.qa_chain.astream(input, config=config, **kwargs)
        )
        async for chunk in stream_iter:
            yield chunk

    def summarize(
        self,
        instruction: str | None = None,
        config: RunnableConfig | None = None,
        *,
        llm: Any = None,
    ) -> str:
        """Generate a transcript-wide summary using an explicit operation-local LLM."""
        if self._summary_released:
            _raise_released_summary_error("")
        effective_instruction = (
            instruction.strip()
            if isinstance(instruction, str) and instruction.strip()
            else AUTO_SUMMARY_INSTRUCTION
        )
        if self.requires_operation_dependencies:
            if llm is None:
                raise MissingPipelineDependencyError(
                    "Explicit operation-local LLM instance is required for summary generation."
                )
            if self._summary_context is None:
                _raise_released_summary_error("")
            ctx = self._summary_context
            secrets = extract_secret_values(
                getattr(llm, "google_api_key", None),
                getattr(llm, "api_key", None),
            )
            prompt_value = ctx.summary_prompt.invoke(
                {
                    "instruction": effective_instruction,
                    "coverage_notice": ctx.coverage_notice,
                    "escaped_transcript": ctx.escaped_transcript,
                }
            )
            try:
                raw_summary = llm.invoke(prompt_value)
            except GeminiAPIError:
                raise
            except GEMINI_API_EXCEPTIONS as exc:
                raise to_gemini_api_error(exc, "summarization", secrets) from exc
            parsed = StrOutputParser().invoke(raw_summary)
            return _validate_non_empty_summary(parsed)

        assert self.summary_chain is not None
        if config is None:
            return self.summary_chain.invoke(effective_instruction)
        return self.summary_chain.invoke(effective_instruction, config=config)

    def release_summary_resources(self) -> None:
        """Drop summarization payload/closures while keeping coverage metadata, transcript, and Q&A intact."""
        self._summary_released = True
        self._summary_context = None
        self.summary_chain = _RELEASED_SUMMARY_CHAIN

    def release_transcript_resources(self) -> None:
        """Drop retained transcript reference when ownership transfers or job resources are cleared."""
        self.transcript_data = None


def _validate_segments_within_limits(
    segments: Sequence[TranscriptSegment] | None,
    settings: Settings,
) -> None:
    """Validate transcript segment count and video duration before joining or splitting."""
    if not segments:
        return
    if len(segments) > settings.max_transcript_segments:
        raise TranscriptLimitExceededError(
            f"Video transcript has too many segments ({len(segments)} > "
            f"{settings.max_transcript_segments} limit)."
        )
    max_end = max(
        (float(seg.end) for seg in segments if is_valid_timestamp_segment(seg)),
        default=0.0,
    )
    if max_end > float(settings.max_video_duration_seconds):
        raise TranscriptLimitExceededError(
            f"Video duration (~{math.ceil(max_end)}s) exceeds the maximum allowed "
            f"{settings.max_video_duration_seconds}s limit."
        )


def _callable_accepts_kwarg(fn: Callable[..., object], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def _load_transcript_for_pipeline(
    video_id: str,
    settings: Settings,
    *,
    supadata_quota_gate: Any = None,
) -> tuple[str, list[TranscriptSegment] | None, FetchedTranscriptData | None]:
    """Load timestamped segments and metadata unless a plain-text `fetch_transcript` mock is active."""
    segments_fn = (
        fetch_transcript_segments
        if fetch_transcript_segments is not _DEFAULT_FETCH_TRANSCRIPT_SEGMENTS
        else (
            transcript_module.fetch_transcript_segments
            if transcript_module.fetch_transcript_segments is not _DEFAULT_FETCH_TRANSCRIPT_SEGMENTS
            else None
        )
    )
    if segments_fn is not None:
        segments = list(segments_fn(video_id=video_id, settings=settings))
        _validate_segments_within_limits(segments, settings)
        return join_transcript_segments(segments), segments, None

    if fetch_transcript is not _DEFAULT_FETCH_TRANSCRIPT:
        transcript = fetch_transcript(
            video_id=video_id,
            languages=settings.transcript_languages,
        )
        return transcript, None, None

    if transcript_module.fetch_transcript is not _DEFAULT_FETCH_TRANSCRIPT:
        transcript = transcript_module.fetch_transcript(
            video_id=video_id,
            languages=settings.transcript_languages,
        )
        return transcript, None, None

    meta_fn = (
        fetch_transcript_with_metadata
        if fetch_transcript_with_metadata is not _DEFAULT_FETCH_TRANSCRIPT_WITH_METADATA
        else transcript_module.fetch_transcript_with_metadata
    )
    meta_kwargs: dict[str, Any] = {"video_id": video_id, "settings": settings}
    if supadata_quota_gate is not None and _callable_accepts_kwarg(
        meta_fn, "supadata_quota_gate"
    ):
        meta_kwargs["supadata_quota_gate"] = supadata_quota_gate
    fetched = meta_fn(**meta_kwargs)
    segments = list(fetched.segments)
    _validate_segments_within_limits(segments, settings)
    return join_transcript_segments(segments), segments, fetched


def _redact_gemini_api_error(
    exc: GeminiAPIError,
    secrets: Sequence[str],
) -> GeminiAPIError:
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


def _assemble_rag_pipeline(
    video_id: str,
    settings: Settings | RuntimeSettings | None = None,
    on_stage: Callable[[str], None] | None = None,
    *,
    embedding_credentials_resolver: Callable[[], tuple[str, tuple[str, ...]]] | None = None,
    before_embedding_dispatch: Callable[[], None] | None = None,
    supadata_quota_gate: Any = None,
) -> ClipSensePipeline:
    def _notify(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage)

    _notify("validating_video")
    active_settings = settings if settings is not None else load_config()
    canonical_video_id = extract_video_id(video_id)

    _notify("extracting_transcript")
    transcript, segments, fetched_meta = _load_transcript_for_pipeline(
        video_id=canonical_video_id,
        settings=active_settings,  # type: ignore[arg-type]
        supadata_quota_gate=supadata_quota_gate,
    )
    _validate_segments_within_limits(segments, active_settings)  # type: ignore[arg-type]
    if isinstance(transcript, str) and len(transcript) > active_settings.max_transcript_chars:
        raise TranscriptLimitExceededError(
            f"Video transcript is too long ({len(transcript)} characters > "
            f"{active_settings.max_transcript_chars} limit)."
        )
    chunks = split_transcript(
        transcript=transcript,
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
    )
    if len(chunks) > active_settings.max_transcript_chunks:
        raise TranscriptLimitExceededError(
            f"Video transcript produces too many chunks ({len(chunks)} > "
            f"{active_settings.max_transcript_chunks} limit)."
        )
    grounded_chunks = attach_timestamp_metadata(
        chunks=chunks,
        transcript=transcript,
        segments=segments,
        video_id=canonical_video_id,
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
    )
    retained_segments = fetched_meta.segments if fetched_meta is not None else segments
    retained_transcript = build_retained_transcript(
        video_id=canonical_video_id,
        segments=retained_segments,
        fallback_text=transcript if retained_segments is None else None,
        language=fetched_meta.language if fetched_meta is not None else None,
        language_code=fetched_meta.language_code if fetched_meta is not None else None,
        is_generated=fetched_meta.is_generated if fetched_meta is not None else None,
    )
    segments = None

    _notify("generating_embeddings")
    # Resolve credentials only after transcript retrieval/preprocessing finishes.
    if embedding_credentials_resolver is not None:
        embedding_api_key, resolved_secrets = embedding_credentials_resolver()
        if type(embedding_api_key) is not str or not embedding_api_key:
            raise ConfigurationError("Gemini API key is missing for embedding generation.")
        op_secrets: tuple[str, ...] = tuple(
            dict.fromkeys((*resolved_secrets, *extract_secret_values(embedding_api_key)))
        )
    else:
        if not isinstance(active_settings, Settings):
            raise ConfigurationError("Gemini API key is missing for embedding generation.")
        embedding_api_key = active_settings.gemini_api_key
        op_secrets = tuple(extract_secret_values(embedding_api_key))

    embeddings: Any = None
    try:
        embeddings = create_embeddings(
            model=active_settings.embedding_model,
            api_key=embedding_api_key,
            timeout=active_settings.request_timeout,
        )
        op_secrets = tuple(
            dict.fromkeys(
                (
                    *op_secrets,
                    *extract_secret_values(
                        getattr(embeddings, "google_api_key", None),
                        getattr(embeddings, "api_key", None),
                    ),
                )
            )
        )
        # Revalidate immediately before provider dispatch; finally closes client on stale auth.
        if before_embedding_dispatch is not None:
            before_embedding_dispatch()
        vector_store = create_vector_store(documents=grounded_chunks, embeddings=embeddings)
        detach_vector_store_embeddings(vector_store)
    except GeminiAPIError as exc:
        redacted = _redact_gemini_api_error(exc, op_secrets)
        if redacted is exc:
            raise
        raise redacted from exc.__cause__
    except GEMINI_API_EXCEPTIONS as exc:
        raise to_gemini_api_error(exc, "embedding generation", op_secrets) from exc
    finally:
        close_operation_client_sync(embeddings)

    _notify("building_index")
    retrieval_config = RetrievalConfig(
        search_type=active_settings.retriever_search_type,
        k=active_settings.retriever_k,
    )
    retriever = create_retriever(
        vector_store=vector_store,
        search_type=retrieval_config.search_type,
        k=retrieval_config.k,
    )

    _notify("preparing_assistant")
    prompt = create_qa_prompt()
    conversational_prompt = create_conversational_qa_prompt()
    summary_context = prepare_summary_context(
        transcript=transcript,
        max_chars=active_settings.summary_max_chars,
        window_chars=active_settings.summary_sample_window_chars,
    )
    return ClipSensePipeline(
        video_id=canonical_video_id,
        summary_coverage=summary_context.coverage,
        retriever=retriever,
        qa_prompt=prompt,
        conversational_qa_prompt=conversational_prompt,
        transcript_data=retained_transcript,
        vector_store=vector_store,
        retrieval_config=retrieval_config,
        summary_context=summary_context,
        credential_decoupled=True,
    )


def build_rag_pipeline(
    video_id: str,
    settings: Settings | None = None,
) -> ClipSensePipeline:
    """Build the complete ClipSense RAG chain for a YouTube URL or video ID.

    Connects the six pipeline stages in sequence:
    1. Transcript extraction
    2. Text splitting
    3. Gemini embedding generation
    4. FAISS vector store creation
    5. Retriever initialization
    6. RAG & summarization chain initialization
    """
    return _assemble_rag_pipeline(video_id=video_id, settings=settings)


def build_rag_pipeline_with_stages(
    video_id: str,
    settings: Settings | RuntimeSettings | None = None,
    on_stage: Callable[[str], None] | None = None,
    *,
    embedding_credentials_resolver: Callable[[], tuple[str, tuple[str, ...]]] | None = None,
    before_embedding_dispatch: Callable[[], None] | None = None,
    supadata_quota_gate: Any = None,
) -> ClipSensePipeline:
    """Build the ClipSense RAG pipeline while reporting stage transitions."""
    return _assemble_rag_pipeline(
        video_id=video_id,
        settings=settings,
        on_stage=on_stage,
        embedding_credentials_resolver=embedding_credentials_resolver,
        before_embedding_dispatch=before_embedding_dispatch,
        supadata_quota_gate=supadata_quota_gate,
    )
