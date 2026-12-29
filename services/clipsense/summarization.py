"""Transcript preparation, delimiter escaping, and summarization chain construction."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda

from services.clipsense.config import SUMMARY_MAX_CHARS, SUMMARY_SAMPLE_WINDOW_CHARS
from services.clipsense.errors import (
    EmptyLLMResponseError,
    GEMINI_API_EXCEPTIONS,
    GeminiAPIError,
    extract_secret_values,
    to_gemini_api_error,
)
from services.clipsense.prompts import AUTO_SUMMARY_INSTRUCTION, create_summary_prompt
from services.clipsense.qa_chain import create_llm

_WHITESPACE_PATTERN = re.compile(r"\s+")
_TRANSCRIPT_TAG_PATTERN = re.compile(
    r"<\s*(/?)\s*transcript(?P<rest>(?:[\s/][^>]*)?)>",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SummaryCoverage:
    """Non-sensitive transcript coverage metrics for summarization."""

    total_chars: int
    represented_chars: int
    is_sampled: bool
    window_count: int
    coverage_ratio: float
    coverage_notice: str


@dataclass(frozen=True)
class SummaryTranscriptInput:
    """Prepared transcript payload and coverage metadata for summarization."""

    text: str
    total_chars: int
    represented_chars: int
    is_sampled: bool
    window_count: int
    coverage_ratio: float
    coverage_notice: str


def normalize_transcript_for_summary(transcript: str) -> str:
    """Validate and collapse excessive whitespace in a raw transcript string."""
    if not isinstance(transcript, str):
        raise ValueError("Transcript text must not be empty.")
    normalized = _WHITESPACE_PATTERN.sub(" ", transcript).strip()
    if not normalized:
        raise ValueError("Transcript text must not be empty.")
    return normalized


def escape_transcript_delimiters(text: str) -> str:
    """Neutralize `<transcript>` and `</transcript>` tags inside untrusted captions."""

    def _replace(match: re.Match[str]) -> str:
        rest = (match.group("rest") or "").rstrip()
        return f"[{match.group(1)}transcript{rest}]"

    return _TRANSCRIPT_TAG_PATTERN.sub(_replace, text)


def _worst_case_framing_overhead(window_count: int) -> int:
    max_header_len = len(f"[Excerpt {window_count}/{window_count} | ~100%-100%]\n")
    separator_len = 2 * (window_count - 1)
    return window_count * max_header_len + separator_len


def _compute_sampling_layout(
    total_chars: int,
    max_chars: int,
    window_chars: int,
) -> tuple[int, int]:
    """Choose an odd deterministic window count (>= 3) and width fitting within max_chars."""
    max_windows = min(max_chars // window_chars, total_chars // window_chars)
    if max_windows % 2 == 0:
        max_windows -= 1
    for candidate in range(max_windows, 2, -2):
        if (
            candidate * window_chars + _worst_case_framing_overhead(candidate) <= max_chars
            and candidate * window_chars < total_chars
        ):
            return candidate, window_chars

    window_count = 3
    available_content_chars = max_chars - _worst_case_framing_overhead(window_count)
    effective_window_chars = min(window_chars, available_content_chars // window_count)
    return window_count, effective_window_chars


def _snap_window_bounds(text: str, raw_start: int, raw_end: int) -> tuple[int, int]:
    """Snap slice bounds inward to word boundaries, falling back to raw bounds."""
    length = len(text)
    start = raw_start
    if start > 0:
        if text[start].isspace():
            start += 1
        elif not text[start - 1].isspace():
            next_space = text.find(" ", start, raw_end)
            if next_space != -1:
                start = next_space + 1

    end = raw_end
    if end < length:
        if text[end].isspace():
            pass
        elif end > start and text[end - 1].isspace():
            end -= 1
        else:
            prev_space = text.rfind(" ", start, end)
            if prev_space != -1:
                end = prev_space

    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1

    if start < end:
        return start, end

    fallback_start, fallback_end = raw_start, raw_end
    while fallback_start < fallback_end and text[fallback_start].isspace():
        fallback_start += 1
    while fallback_end > fallback_start and text[fallback_end - 1].isspace():
        fallback_end -= 1
    if fallback_start < fallback_end:
        return fallback_start, fallback_end
    return raw_start, raw_end


def _sample_stratified_windows(
    normalized: str,
    max_chars: int,
    window_chars: int,
) -> SummaryTranscriptInput:
    """Sample non-overlapping windows across the full transcript span within budget."""
    total_chars = len(normalized)
    window_count, effective_window_chars = _compute_sampling_layout(
        total_chars=total_chars,
        max_chars=max_chars,
        window_chars=window_chars,
    )
    span = total_chars - effective_window_chars

    formatted_excerpts: list[str] = []
    represented_chars = 0
    prev_end = 0

    for idx in range(window_count):
        raw_start = span if idx == window_count - 1 else (idx * span) // (window_count - 1)
        raw_start = max(raw_start, prev_end)
        raw_end = (
            total_chars
            if idx == window_count - 1
            else min(total_chars, raw_start + effective_window_chars)
        )

        start, end = _snap_window_bounds(normalized, raw_start, raw_end)
        prev_end = end
        slice_text = normalized[start:end]
        represented_chars += len(slice_text)

        start_pct = round((100 * start) / total_chars)
        end_pct = round((100 * end) / total_chars)
        header = f"[Excerpt {idx + 1}/{window_count} | ~{start_pct}%-{end_pct}%]"
        formatted_excerpts.append(f"{header}\n{slice_text}")

    assembled_text = "\n\n".join(formatted_excerpts)
    coverage_ratio = represented_chars / total_chars
    coverage_pct = coverage_ratio * 100.0
    coverage_notice = (
        f"Partial sampled coverage: showing {window_count} stratified timeline excerpts "
        f"covering {represented_chars} of {total_chars} characters ({coverage_pct:.1f}% "
        "of the full transcript). Intermediate sections between excerpts were omitted."
    )
    return SummaryTranscriptInput(
        text=assembled_text,
        total_chars=total_chars,
        represented_chars=represented_chars,
        is_sampled=True,
        window_count=window_count,
        coverage_ratio=coverage_ratio,
        coverage_notice=coverage_notice,
    )


def prepare_summary_transcript(
    transcript: str,
    max_chars: int = SUMMARY_MAX_CHARS,
    window_chars: int = SUMMARY_SAMPLE_WINDOW_CHARS,
) -> SummaryTranscriptInput:
    """Prepare full or stratified-sampled transcript input within max_chars budget."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 500:
        raise ValueError("max_chars must be an integer of at least 500.")
    if isinstance(window_chars, bool) or not isinstance(window_chars, int) or window_chars < 100:
        raise ValueError("window_chars must be an integer of at least 100.")

    normalized = normalize_transcript_for_summary(transcript)
    total_chars = len(normalized)
    if total_chars <= max_chars:
        return SummaryTranscriptInput(
            text=normalized,
            total_chars=total_chars,
            represented_chars=total_chars,
            is_sampled=False,
            window_count=1,
            coverage_ratio=1.0,
            coverage_notice=(
                f"Complete transcript coverage: full transcript provided "
                f"({total_chars} of {total_chars} characters, 100.0%)."
            ),
        )

    return _sample_stratified_windows(
        normalized=normalized,
        max_chars=max_chars,
        window_chars=window_chars,
    )


def _normalize_instruction(instruction: str | None) -> str:
    if isinstance(instruction, str) and instruction.strip():
        return instruction.strip()
    return AUTO_SUMMARY_INSTRUCTION


def _validate_non_empty_summary(summary: str) -> str:
    if not isinstance(summary, str) or not summary.strip():
        raise EmptyLLMResponseError(
            "Gemini returned an empty summary response. Please try again."
        )
    return summary


def build_summary_chain_with_coverage(
    transcript: str,
    llm: Runnable | None = None,
    prompt: ChatPromptTemplate | None = None,
    max_chars: int = SUMMARY_MAX_CHARS,
    window_chars: int = SUMMARY_SAMPLE_WINDOW_CHARS,
) -> tuple[Runnable[str, str], SummaryCoverage]:
    """Build an LCEL summarization chain and non-sensitive coverage metrics with zero build-time LLM calls."""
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
    escaped_transcript = escape_transcript_delimiters(summary_input.text)
    summary_prompt = prompt if prompt is not None else create_summary_prompt()
    summary_llm = llm if llm is not None else create_llm()
    secrets = extract_secret_values(
        getattr(summary_llm, "google_api_key", None),
        getattr(summary_llm, "api_key", None),
    )

    def _build_prompt_inputs(instruction: str) -> dict[str, str]:
        return {
            "instruction": _normalize_instruction(instruction),
            "coverage_notice": summary_input.coverage_notice,
            "escaped_transcript": escaped_transcript,
        }

    def _invoke_llm_safely(prompt_input: Any) -> Any:
        try:
            return summary_llm.invoke(prompt_input)
        except GeminiAPIError:
            raise
        except GEMINI_API_EXCEPTIONS as exc:
            raise to_gemini_api_error(exc, "summarization", secrets) from exc

    chain = (
        RunnableLambda(_build_prompt_inputs)
        | summary_prompt
        | RunnableLambda(_invoke_llm_safely)
        | StrOutputParser()
        | RunnableLambda(_validate_non_empty_summary)
    )
    return chain, coverage


def create_summary_chain(
    transcript: str,
    llm: Runnable | None = None,
    prompt: ChatPromptTemplate | None = None,
    max_chars: int = SUMMARY_MAX_CHARS,
    window_chars: int = SUMMARY_SAMPLE_WINDOW_CHARS,
) -> Runnable[str, str]:
    """Build an LCEL summarization chain over the prepared transcript with zero build-time LLM calls."""
    chain, _coverage = build_summary_chain_with_coverage(
        transcript=transcript,
        llm=llm,
        prompt=prompt,
        max_chars=max_chars,
        window_chars=window_chars,
    )
    return chain
