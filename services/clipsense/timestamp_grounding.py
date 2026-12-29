"""Timestamp projection, source citation grounding, and abstention helpers for ClipSense."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any, Literal

from langchain_core.documents import Document

from services.clipsense.config import CHUNK_OVERLAP, CHUNK_SIZE
from services.clipsense.transcript import TranscriptSegment
from services.clipsense.url_utils import extract_video_id, is_valid_video_id

TimestampStatus = Literal["available", "unavailable"]

_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", " ", "")
_COMPILED_SEPARATORS: dict[str, re.Pattern[str]] = {
    sep: re.compile(re.escape(sep)) for sep in ("\n\n", "\n", " ")
}
_OVERLAP_TIME_EPSILON = 1e-9
_ABSTENTION_PHRASES: tuple[str, ...] = (
    "i don't know",
    "i do not know",
    "context is insufficient",
    "insufficient context",
    "insufficient information",
    "does not provide enough information",
    "not mentioned in the provided transcript",
    "transcript does not mention",
    "provided context does not",
)
_CORE_REFUSAL_PHRASES: tuple[str, ...] = _ABSTENTION_PHRASES[:6]
_SENTENCE_OR_LINE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_ABSTENTION_SUBJECT_RE = (
    r"(?:the\s+)?(?:provided\s+|available\s+)?"
    r"(?:transcript|context|video|speaker|excerpt|source|passage|text|document)"
)
_ABSTENTION_NEG_RE = r"(?:does\s+not|doesn't|did\s+not|didn't)"
_ABSTENTION_VERB_RE = (
    r"(?:mention|specify|state|provide|contain|include|give|"
    r"indicate|identify|establish|name|reveal|disclose|say)"
)
_ABSTENTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(rf"\b{_ABSTENTION_SUBJECT_RE}\s+{_ABSTENTION_NEG_RE}\s+{_ABSTENTION_VERB_RE}\b"),
    re.compile(
        rf"\b{_ABSTENTION_SUBJECT_RE}\s+"
        r"(?:discusses|mentions|covers|notes|states)\s+"
        r"[^.?!]{1,120}\bbut\s+"
        rf"{_ABSTENTION_NEG_RE}\s+{_ABSTENTION_VERB_RE}\b"
    ),
    re.compile(
        r"\bno\s+(?:specific|exact)\s+[a-z][a-z\s-]{0,30}?\s+"
        r"(?:is|are|was|were)\s+"
        r"(?:mentioned|provided|given|stated|specified|included|identified|established)\b"
    ),
    re.compile(
        r"\b(?:this|that|such)\s+information\s+is\s+not\s+"
        r"(?:provided|mentioned|stated|specified|available|found|included|established)\b"
    ),
    re.compile(
        r"\bnot\s+(?:mentioned|stated|specified|provided|included|established|found)\s+"
        r"in\s+the\s+(?:provided\s+|available\s+)?(?:transcript|context|video|excerpt)\b"
    ),
)
# Only treat contrastive pivots like ", but <positive claim>" or ". However, ..." as overriding
# abstention; omit "Instead," so false-premise corrections ("I don't know... Instead, ...") stay abstentions.
_MIXED_CONTRAST_PIVOT_RE = re.compile(
    r"(?:,\s*but\s+(?:(?:the\s+)?(?:speaker|transcript|video|context)\s+)?"
    r"(?:identifies|states|mentions|explains|notes|provides|gives|says|shows|reports|confirms)\b|"
    r"[.?!]\s+(?:however|nevertheless|nonetheless)\b[,:]?\s+[^.?!]{3,})"
)


@dataclass(frozen=True)
class SegmentCharSpan:
    """Character-offset projection of a transcript segment onto the joined transcript."""

    segment: TranscriptSegment
    char_start: int
    char_end: int
    content_start: int
    content_end: int
    has_text: bool
    has_valid_time: bool


@dataclass(frozen=True)
class RetrievedSource:
    """Structured source reference derived from a single retrieved transcript chunk."""

    rank: int
    chunk_id: int | None
    video_id: str | None
    start_seconds: float | None
    end_seconds: float | None
    timestamp_status: TimestampStatus
    url: str | None
    snippet: str
    char_start: int | None = None
    char_end: int | None = None
    alignment_note: str | None = None


@dataclass(frozen=True)
class GroundedAnswer:
    """QA response paired with structured references to retrieved transcript chunks."""

    answer: str
    sources: tuple[RetrievedSource, ...]
    source_basis: Literal["retrieved_context"] = "retrieved_context"
    is_abstention: bool = False


def join_transcript_segments(segments: Sequence[TranscriptSegment]) -> str:
    """Concatenate segment text with single spaces, matching `fetch_transcript`."""
    return " ".join(seg.text for seg in segments)


def _is_valid_non_negative_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    numeric = float(value)
    return math.isfinite(numeric) and numeric >= 0.0


def is_valid_timestamp_segment(seg: TranscriptSegment) -> bool:
    """Return True when segment start, duration, and end are finite non-negative numbers with end >= start."""
    start = getattr(seg, "start", None)
    duration = getattr(seg, "duration", None)
    end = getattr(seg, "end", None)
    return (
        _is_valid_non_negative_number(start)
        and _is_valid_non_negative_number(duration)
        and _is_valid_non_negative_number(end)
        and float(end) >= float(start)
    )


def build_segment_char_spans(
    segments: Sequence[TranscriptSegment],
) -> tuple[str, list[SegmentCharSpan]]:
    """Build the joined transcript and exact character spans for each segment."""
    transcript = join_transcript_segments(segments)
    spans: list[SegmentCharSpan] = []
    offset = 0
    for idx, seg in enumerate(segments):
        if idx > 0:
            offset += 1
        text = seg.text
        char_start = offset
        char_end = char_start + len(text)
        offset = char_end

        has_text = bool(text.strip())
        if has_text:
            leading_ws = len(text) - len(text.lstrip())
            trailing_ws = len(text) - len(text.rstrip())
            content_start = char_start + leading_ws
            content_end = char_end - trailing_ws
        else:
            content_start = char_start
            content_end = char_start

        spans.append(
            SegmentCharSpan(
                segment=seg,
                char_start=char_start,
                char_end=char_end,
                content_start=content_start,
                content_end=content_end,
                has_text=has_text,
                has_valid_time=is_valid_timestamp_segment(seg),
            )
        )
    return transcript, spans


def _split_span_with_separator(
    transcript: str,
    start: int,
    end: int,
    separator: str,
) -> list[tuple[int, int]]:
    if end <= start:
        return []
    if not separator:
        return [(idx, idx + 1) for idx in range(start, end)]

    pattern = _COMPILED_SEPARATORS.get(separator) or re.compile(re.escape(separator))
    matches = list(pattern.finditer(transcript, start, end))
    if not matches:
        return [(start, end)]

    spans: list[tuple[int, int]] = []
    if matches[0].start() > start:
        spans.append((start, matches[0].start()))
    for idx, match in enumerate(matches):
        span_start = match.start()
        span_end = matches[idx + 1].start() if idx + 1 < len(matches) else end
        if span_end > span_start:
            spans.append((span_start, span_end))
    return spans


def _join_span_docs(
    transcript: str,
    doc_spans: Sequence[tuple[int, int]],
) -> tuple[str, int, int] | None:
    if not doc_spans:
        return None
    raw_start = doc_spans[0][0]
    raw_end = doc_spans[-1][1]
    raw_text = transcript[raw_start:raw_end]
    stripped = raw_text.strip()
    if not stripped:
        return None
    leading_ws = len(raw_text) - len(raw_text.lstrip())
    trailing_ws = len(raw_text) - len(raw_text.rstrip())
    return (stripped, raw_start + leading_ws, raw_end - trailing_ws)


def _merge_span_splits(
    transcript: str,
    splits: Sequence[tuple[int, int]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, int, int]]:
    docs: list[tuple[str, int, int]] = []
    current_doc: deque[tuple[int, int]] = deque()
    total = 0

    for span_start, span_end in splits:
        piece_len = span_end - span_start
        if total + piece_len > chunk_size and current_doc:
            joined = _join_span_docs(transcript, current_doc)
            if joined is not None:
                docs.append(joined)
            while total > chunk_overlap or (total + piece_len > chunk_size and total > 0):
                popped_start, popped_end = current_doc.popleft()
                total -= popped_end - popped_start
        current_doc.append((span_start, span_end))
        total += piece_len

    joined = _join_span_docs(transcript, current_doc)
    if joined is not None:
        docs.append(joined)
    return docs


def compute_chunk_char_spans(
    transcript: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[tuple[str, int, int]]:
    """Mirror `RecursiveCharacterTextSplitter` deterministically to return `(chunk_text, char_start, char_end)`."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    if (
        isinstance(chunk_overlap, bool)
        or not isinstance(chunk_overlap, int)
        or chunk_overlap < 0
        or chunk_overlap > chunk_size
    ):
        raise ValueError(
            f"chunk_overlap must be an integer in [0, chunk_size], got {chunk_overlap!r}."
        )
    if not isinstance(transcript, str) or not transcript:
        return []

    def _split_recursive(
        start: int,
        end: int,
        separators: tuple[str, ...],
    ) -> list[tuple[str, int, int]]:
        final_chunks: list[tuple[str, int, int]] = []
        separator = separators[-1]
        new_separators: tuple[str, ...] = ()
        for idx, candidate in enumerate(separators):
            if not candidate:
                separator = candidate
                break
            pattern = _COMPILED_SEPARATORS.get(candidate) or re.compile(re.escape(candidate))
            if pattern.search(transcript, start, end) is not None:
                separator = candidate
                new_separators = separators[idx + 1 :]
                break

        splits = _split_span_with_separator(transcript, start, end, separator)
        good_splits: list[tuple[int, int]] = []
        for s_start, s_end in splits:
            if (s_end - s_start) < chunk_size:
                good_splits.append((s_start, s_end))
            else:
                if good_splits:
                    final_chunks.extend(
                        _merge_span_splits(transcript, good_splits, chunk_size, chunk_overlap)
                    )
                    good_splits = []
                if not new_separators:
                    final_chunks.append((transcript[s_start:s_end], s_start, s_end))
                else:
                    final_chunks.extend(_split_recursive(s_start, s_end, new_separators))

        if good_splits:
            final_chunks.extend(
                _merge_span_splits(transcript, good_splits, chunk_size, chunk_overlap)
            )
        return final_chunks

    return _split_recursive(0, len(transcript), _SEPARATORS)


def _normalize_video_id_for_metadata(video_id: str | None) -> str | None:
    if not isinstance(video_id, str) or not video_id.strip():
        return None
    cleaned = video_id.strip()
    if is_valid_video_id(cleaned):
        return cleaned
    try:
        return extract_video_id(cleaned)
    except ValueError:
        return cleaned


def _canonicalize_valid_youtube_id(video_id: str | None) -> str | None:
    if not isinstance(video_id, str) or not video_id.strip():
        return None
    cleaned = video_id.strip()
    if is_valid_video_id(cleaned):
        return cleaned
    try:
        return extract_video_id(cleaned)
    except ValueError:
        return None


def _resolve_chunk_char_spans(
    chunks: Sequence[Document],
    transcript: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int | None, int | None]]:
    if not chunks:
        return []

    computed = compute_chunk_char_spans(
        transcript=transcript,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    if len(computed) == len(chunks) and all(
        span_text == doc.page_content and transcript[c_start:c_end] == doc.page_content
        for (span_text, c_start, c_end), doc in zip(computed, chunks)
    ):
        return [(c_start, c_end) for _, c_start, c_end in computed]

    # Defensive fallback only if `split_transcript` was monkeypatched externally.
    resolved: list[tuple[int | None, int | None]] = []
    min_start = 0
    for doc in chunks:
        piece = doc.page_content
        if not piece:
            resolved.append((None, None))
            continue
        pos = transcript.find(piece, min_start)
        if pos == -1 or transcript.find(piece, pos + 1) != -1:
            resolved.append((None, None))
            continue
        resolved.append((pos, pos + len(piece)))
        min_start = pos + 1
    return resolved


def _has_overlapping_caption_times(valid_spans: Sequence[SegmentCharSpan]) -> bool:
    if len(valid_spans) < 2:
        return False
    max_end = valid_spans[0].segment.end
    for span in valid_spans[1:]:
        if span.segment.start < max_end - _OVERLAP_TIME_EPSILON:
            return True
        max_end = max(max_end, span.segment.end)
    return False


def _align_chunk_to_segments(
    c_start: int | None,
    c_end: int | None,
    seg_spans: Sequence[SegmentCharSpan],
) -> tuple[float | None, float | None, TimestampStatus, str | None]:
    if c_start is None or c_end is None:
        return (
            None,
            None,
            "unavailable",
            "Segment timestamps unavailable (chunk span could not be uniquely verified in transcript).",
        )

    overlapping = [
        sp
        for sp in seg_spans
        if sp.has_text and sp.content_start < c_end and sp.content_end > c_start
    ]
    valid = [sp for sp in overlapping if sp.has_valid_time]
    if not valid:
        note = (
            "Segment timestamps unavailable (overlapping transcript segments have invalid timing metadata)."
            if overlapping
            else "Segment timestamps unavailable (no overlapping transcript segments found)."
        )
        return None, None, "unavailable", note

    raw_start = min(sp.segment.start for sp in valid)
    raw_end = max(raw_start, max(sp.segment.end for sp in valid))
    start_seconds = round(raw_start, 3) + 0.0
    end_seconds = max(start_seconds, round(raw_end, 3) + 0.0)

    excluded_count = len(overlapping) - len(valid)
    has_overlap_times = _has_overlapping_caption_times(valid)
    if excluded_count > 0 and has_overlap_times:
        note = (
            f"Derived from {len(valid)} overlapping caption segment(s) with overlapping timing; "
            f"{excluded_count} segment(s) with invalid timing were excluded."
        )
    elif excluded_count > 0:
        note = (
            f"Derived from {len(valid)} transcript segment(s); "
            f"{excluded_count} segment(s) with invalid timing were excluded."
        )
    elif has_overlap_times:
        note = (
            "Derived from overlapping transcript caption timings; "
            "range spans earliest start to latest end across matched segments."
        )
    else:
        note = None

    return start_seconds, end_seconds, "available", note


def _clone_chunk_with_metadata(
    doc: Document,
    *,
    chunk_id: int,
    video_id: str | None,
    char_start: int | None,
    char_end: int | None,
    start_seconds: float | None,
    end_seconds: float | None,
    timestamp_status: TimestampStatus,
    alignment_note: str | None,
) -> Document:
    metadata = dict(doc.metadata) if isinstance(doc.metadata, Mapping) else {}
    metadata.update(
        {
            "chunk_id": chunk_id,
            "video_id": video_id,
            "char_start": char_start,
            "char_end": char_end,
            "start_seconds": start_seconds,
            "end_seconds": end_seconds,
            "timestamp_status": timestamp_status,
            "alignment_note": alignment_note,
        }
    )
    return Document(page_content=doc.page_content, metadata=metadata)


def attach_timestamp_metadata(
    chunks: Sequence[Document],
    transcript: str,
    segments: Sequence[TranscriptSegment] | None,
    video_id: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Clone Document chunks with verified character spans and aligned timestamp metadata."""
    if not chunks:
        return []

    normalized_video_id = _normalize_video_id_for_metadata(video_id)
    char_spans = _resolve_chunk_char_spans(
        chunks=chunks,
        transcript=transcript,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not segments:
        return [
            _clone_chunk_with_metadata(
                doc,
                chunk_id=idx,
                video_id=normalized_video_id,
                char_start=c_start,
                char_end=c_end,
                start_seconds=None,
                end_seconds=None,
                timestamp_status="unavailable",
                alignment_note="Segment timestamps unavailable (plain-text transcript source).",
            )
            for idx, (doc, (c_start, c_end)) in enumerate(zip(chunks, char_spans))
        ]

    seg_transcript, seg_spans = build_segment_char_spans(segments)
    if transcript != seg_transcript:
        return [
            _clone_chunk_with_metadata(
                doc,
                chunk_id=idx,
                video_id=normalized_video_id,
                char_start=c_start,
                char_end=c_end,
                start_seconds=None,
                end_seconds=None,
                timestamp_status="unavailable",
                alignment_note="Segment timestamps unavailable (transcript text mismatch).",
            )
            for idx, (doc, (c_start, c_end)) in enumerate(zip(chunks, char_spans))
        ]

    grounded: list[Document] = []
    for idx, (doc, (c_start, c_end)) in enumerate(zip(chunks, char_spans)):
        start_seconds, end_seconds, timestamp_status, alignment_note = _align_chunk_to_segments(
            c_start=c_start,
            c_end=c_end,
            seg_spans=seg_spans,
        )
        grounded.append(
            _clone_chunk_with_metadata(
                doc,
                chunk_id=idx,
                video_id=normalized_video_id,
                char_start=c_start,
                char_end=c_end,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                timestamp_status=timestamp_status,
                alignment_note=alignment_note,
            )
        )
    return grounded


def build_youtube_timestamp_url(
    video_id: str | None,
    start_seconds: float | None,
    *,
    timestamp_status: TimestampStatus = "available",
) -> str | None:
    """Build a canonical YouTube watch URL anchored to whole seconds, or None when unavailable/invalid."""
    if timestamp_status != "available":
        return None
    if start_seconds is None or isinstance(start_seconds, bool):
        return None
    if not isinstance(start_seconds, (int, float)):
        return None
    numeric_start = float(start_seconds)
    if not math.isfinite(numeric_start) or numeric_start < 0.0:
        return None
    canonical_id = _canonicalize_valid_youtube_id(video_id)
    if canonical_id is None:
        return None
    return f"https://www.youtube.com/watch?v={canonical_id}&t={int(numeric_start)}s"


def format_source_snippet(text: str, max_chars: int = 240) -> str:
    """Collapse whitespace and cleanly truncate a chunk snippet at a word boundary."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
        raise ValueError(f"max_chars must be a positive integer, got {max_chars!r}.")
    if not isinstance(text, str):
        return ""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    if max_chars <= 3:
        return "..."[:max_chars]

    cutoff = max_chars - 3
    prefix = collapsed[:cutoff]
    if not collapsed[cutoff].isspace():
        last_space = prefix.rfind(" ")
        if last_space > 0:
            prefix = prefix[:last_space]
    return f"{prefix.rstrip()}..."


def _normalize_abstention_text(text: str) -> str:
    return " ".join(text.replace("\u2019", "'").lower().split())


def _matches_abstention_marker(normalized: str) -> bool:
    return any(phrase in normalized for phrase in _ABSTENTION_PHRASES) or any(
        pattern.search(normalized) for pattern in _ABSTENTION_PATTERNS
    )


def detect_answer_abstention(answer: str) -> bool:
    """Conservatively detect transcript-grounded abstention responses without LLM calls.

    Deterministic answer-only heuristics cannot establish semantic abstention with
    100% certainty; this helper targets explicit context-insufficiency statements
    while suppressing mixed answers that pivot to a substantive claim or multi-part
    answers with only an embedded missing sub-fact.
    """
    if not isinstance(answer, str) or not answer.strip():
        return False
    normalized = _normalize_abstention_text(answer)

    if not _matches_abstention_marker(normalized):
        return False

    pivot = _MIXED_CONTRAST_PIVOT_RE.search(normalized)
    if pivot is not None:
        tail = normalized[pivot.start() :]
        if not _matches_abstention_marker(tail):
            return False

    has_core_refusal = any(phrase in normalized for phrase in _CORE_REFUSAL_PHRASES)
    if not has_core_refusal:
        segments = [
            _normalize_abstention_text(part)
            for part in _SENTENCE_OR_LINE_SPLIT_RE.split(answer.strip())
            if part.strip()
        ]
        if segments and not _matches_abstention_marker(segments[0]):
            substantive_non_abstaining = sum(
                1
                for seg in segments
                if len(seg.split()) >= 3 and not _matches_abstention_marker(seg)
            )
            if substantive_non_abstaining >= 2:
                return False

    return True


def _parse_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _parse_non_negative_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0:
        return None
    return numeric


def _resolve_source_video_id(raw_video_id: Any, default_video_id: str | None) -> str | None:
    resolved = _normalize_video_id_for_metadata(
        raw_video_id if isinstance(raw_video_id, str) else None
    )
    if resolved is not None:
        return resolved
    return _normalize_video_id_for_metadata(default_video_id)


def _sanitize_timing_fields(
    raw_status: Any,
    raw_start: Any,
    raw_end: Any,
    alignment_note: str | None,
) -> tuple[TimestampStatus, float | None, float | None, str | None]:
    if raw_status == "unavailable":
        return "unavailable", None, None, alignment_note
    if raw_status not in (None, "available"):
        return (
            "unavailable",
            None,
            None,
            alignment_note or "Segment timestamps unavailable (unrecognized timestamp status).",
        )

    parsed_start = _parse_non_negative_finite_float(raw_start)
    parsed_end = _parse_non_negative_finite_float(raw_end)
    if parsed_start is None or parsed_end is None or parsed_end < parsed_start:
        if raw_status == "available" or raw_start is not None or raw_end is not None:
            note = alignment_note or "Segment timestamps unavailable (invalid timing metadata)."
        else:
            note = alignment_note
        return "unavailable", None, None, note

    return "available", parsed_start, parsed_end, alignment_note


def _build_validated_source(
    *,
    rank: int,
    raw_chunk_id: Any,
    raw_video_id: Any,
    raw_start: Any,
    raw_end: Any,
    raw_status: Any,
    raw_note: Any,
    raw_char_start: Any,
    raw_char_end: Any,
    raw_snippet_text: Any,
    default_video_id: str | None,
) -> RetrievedSource:
    safe_rank = rank if isinstance(rank, int) and not isinstance(rank, bool) and rank >= 1 else 1
    chunk_id = _parse_non_negative_int(raw_chunk_id)
    char_start = _parse_non_negative_int(raw_char_start)
    char_end = _parse_non_negative_int(raw_char_end)
    if char_start is not None and char_end is not None and char_end < char_start:
        char_start, char_end = None, None

    video_id = _resolve_source_video_id(raw_video_id, default_video_id)
    alignment_note = raw_note.strip() if isinstance(raw_note, str) and raw_note.strip() else None

    timestamp_status, start_seconds, end_seconds, alignment_note = _sanitize_timing_fields(
        raw_status=raw_status,
        raw_start=raw_start,
        raw_end=raw_end,
        alignment_note=alignment_note,
    )
    url = build_youtube_timestamp_url(
        video_id,
        start_seconds,
        timestamp_status=timestamp_status,
    )
    snippet_text = raw_snippet_text if isinstance(raw_snippet_text, str) else str(raw_snippet_text or "")
    snippet = format_source_snippet(snippet_text)

    return RetrievedSource(
        rank=safe_rank,
        chunk_id=chunk_id,
        video_id=video_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        timestamp_status=timestamp_status,
        url=url,
        snippet=snippet,
        char_start=char_start,
        char_end=char_end,
        alignment_note=alignment_note,
    )


def sanitize_retrieved_source(
    source: RetrievedSource,
    *,
    default_video_id: str | None = None,
) -> RetrievedSource:
    """Validate and sanitize a RetrievedSource so non-finite or inverted timing never leaks."""
    return _build_validated_source(
        rank=source.rank,
        raw_chunk_id=source.chunk_id,
        raw_video_id=source.video_id,
        raw_start=source.start_seconds,
        raw_end=source.end_seconds,
        raw_status=source.timestamp_status,
        raw_note=source.alignment_note,
        raw_char_start=source.char_start,
        raw_char_end=source.char_end,
        raw_snippet_text=source.snippet,
        default_video_id=default_video_id,
    )


def build_retrieved_sources(
    docs: Sequence[Document],
    default_video_id: str | None = None,
) -> tuple[RetrievedSource, ...]:
    """Convert retrieved LangChain Documents into defensively validated RetrievedSource records."""
    sources: list[RetrievedSource] = []
    for rank, doc in enumerate(docs, start=1):
        raw_metadata = getattr(doc, "metadata", None)
        metadata = raw_metadata if isinstance(raw_metadata, Mapping) else {}
        sources.append(
            _build_validated_source(
                rank=rank,
                raw_chunk_id=metadata.get("chunk_id"),
                raw_video_id=metadata.get("video_id"),
                raw_start=metadata.get("start_seconds"),
                raw_end=metadata.get("end_seconds"),
                raw_status=metadata.get("timestamp_status"),
                raw_note=metadata.get("alignment_note"),
                raw_char_start=metadata.get("char_start"),
                raw_char_end=metadata.get("char_end"),
                raw_snippet_text=getattr(doc, "page_content", ""),
                default_video_id=default_video_id,
            )
        )
    return tuple(sources)
