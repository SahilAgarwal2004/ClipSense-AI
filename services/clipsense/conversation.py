"""Bounded, prompt-injection-safe multi-turn conversation utilities for ClipSense."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any, Literal

from services.clipsense.timestamp_grounding import detect_answer_abstention

MAX_QUESTION_CHARS = 1000
MAX_HISTORY_TURNS = 6
MAX_TURN_CHARS = 1000
MAX_TOTAL_HISTORY_CHARS = 4000
MAX_ANCHOR_USER_CHARS = 160
MAX_ANCHOR_ASSISTANT_CHARS = 120
MAX_RETRIEVAL_QUERY_CHARS = 400

_VALID_ROLES = frozenset({"user", "assistant"})

_DELIMITER_TAG_PATTERN = re.compile(
    r"<\s*(?P<slash>/?)\s*(?P<tag>conversation_history|transcript_context|transcript)"
    r"(?P<rest>(?:[\s/][^>]*)?)>",
    re.IGNORECASE,
)

_SELF_REFERENTIAL_VIDEO_PATTERN = re.compile(
    r"\b(?:in\s+)?(?:this|the)\s+video\b",
    re.IGNORECASE,
)

_WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")

_ANAPHORIC_PRONOUN_PATTERN = re.compile(
    r"\b(?:it|its|they|them|their|theirs|he|him|his|she|her|hers|"
    r"this|that|these|those|there|one|ones)\b",
    re.IGNORECASE,
)

_CONTINUATION_OPENER_PATTERN = re.compile(
    r"^(?:and|also|but|so|then|why|how\s+come|what\s+about|how\s+about|"
    r"tell\s+me\s+more|elaborate|explain|clarify|continue|more\s+on|what\s+else|"
    r"the\s+first|the\s+second|the\s+third|the\s+last|the\s+previous|"
    r"that\s+point|that\s+step|that\s+example)\b",
    re.IGNORECASE,
)

_CONTINUATION_PHRASE_PATTERN = re.compile(
    r"\b(?:how\s+come|what\s+about|how\s+about|tell\s+me\s+more|more\s+on|"
    r"what\s+else|the\s+first|the\s+second|the\s+third|the\s+last|"
    r"the\s+previous|that\s+point|that\s+step|that\s+example)\b",
    re.IGNORECASE,
)

_MARKDOWN_LINK_PATTERN = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_MARKDOWN_HEADING_OR_QUOTE_PATTERN = re.compile(r"^\s*(?:#{1,6}\s*|>\s*|[-*+]\s+|\d+\.\s+)", re.MULTILINE)
_MARKDOWN_DECORATION_PATTERN = re.compile(r"[`*_~]+")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class ChatTurn:
    """Single normalized conversation turn between user and assistant."""

    role: Literal["user", "assistant"]
    content: str


def normalize_question(question: str) -> str:
    """Validate and trim a user question, enforcing MAX_QUESTION_CHARS."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")
    cleaned = question.strip()
    if len(cleaned) > MAX_QUESTION_CHARS:
        raise ValueError(
            f"Question must not exceed {MAX_QUESTION_CHARS} characters "
            f"(received {len(cleaned)})."
        )
    return cleaned


def escape_conversation_delimiters(text: str) -> str:
    """Neutralize prompt delimiter tags inside untrusted dialogue or transcript text."""

    def _replace(match: re.Match[str]) -> str:
        slash = match.group("slash")
        tag = match.group("tag").lower()
        rest = (match.group("rest") or "").rstrip()
        return f"[{slash}{tag}{rest}]"

    return _DELIMITER_TAG_PATTERN.sub(_replace, text)


def _truncate_word_boundary(text: str, max_chars: int, suffix: str = "...") -> str:
    """Truncate text at a word boundary without exceeding max_chars."""
    if len(text) <= max_chars:
        return text
    if max_chars <= len(suffix):
        return text[:max_chars]

    budget = max_chars - len(suffix)
    prefix = text[:budget]
    if not text[budget].isspace() and not prefix[-1].isspace():
        space_idx = prefix.rfind(" ")
        if space_idx > 0:
            prefix = prefix[:space_idx]
    clipped = prefix.rstrip()
    if not clipped:
        clipped = text[:budget].rstrip()
    return f"{clipped}{suffix}"


def format_conversation_history(history: Sequence[ChatTurn]) -> str:
    """Format normalized turns deterministically for conversational prompt injection isolation."""
    if not history:
        return ""
    lines: list[str] = []
    for idx, turn in enumerate(history, start=1):
        role_label = "User" if turn.role == "user" else "Assistant"
        safe_content = escape_conversation_delimiters(turn.content)
        lines.append(f"[Turn {idx} | {role_label}]: {safe_content}")
    return "\n".join(lines)


def _coerce_turn(raw_turn: ChatTurn | Mapping[str, Any] | object) -> ChatTurn:
    if isinstance(raw_turn, Mapping):
        role = raw_turn.get("role")
        content = raw_turn.get("content")
    else:
        role = getattr(raw_turn, "role", None)
        content = getattr(raw_turn, "content", None)

    if role not in _VALID_ROLES:
        raise ValueError("Chat history turn role must be 'user' or 'assistant'.")
    if not isinstance(content, str):
        raise ValueError("Chat history turn content must be a non-empty string.")

    collapsed = " ".join(content.split())
    if not collapsed:
        raise ValueError("Chat history turn content must not be empty.")

    escaped = escape_conversation_delimiters(collapsed)
    bounded = _truncate_word_boundary(escaped, MAX_TURN_CHARS)
    typed_role: Literal["user", "assistant"] = "user" if role == "user" else "assistant"
    return ChatTurn(role=typed_role, content=bounded)


def normalize_chat_history(
    history: Sequence[ChatTurn | Mapping[str, Any] | object] | None,
) -> tuple[ChatTurn, ...]:
    """Validate, sanitize, truncate, and FIFO-bound conversation history turns."""
    if history is None:
        return ()
    if isinstance(history, (str, bytes)):
        raise ValueError("Chat history must be a sequence of turns.")

    turns = [_coerce_turn(item) for item in history]
    if not turns:
        return ()

    if len(turns) > MAX_HISTORY_TURNS:
        turns = turns[-MAX_HISTORY_TURNS:]

    while turns and len(format_conversation_history(turns)) > MAX_TOTAL_HISTORY_CHARS:
        turns.pop(0)

    return tuple(turns)


def is_follow_up_question(question: str) -> bool:
    """Return True when a question relies on prior dialogue context rather than standing alone."""
    if not isinstance(question, str):
        return False
    cleaned = " ".join(question.split())
    if not cleaned:
        return False

    original_tokens = _WORD_TOKEN_PATTERN.findall(cleaned)
    if 0 < len(original_tokens) <= 3:
        return True

    stripped = " ".join(_SELF_REFERENTIAL_VIDEO_PATTERN.sub(" ", cleaned).split())
    if not stripped:
        return False

    if _ANAPHORIC_PRONOUN_PATTERN.search(stripped):
        return True
    if _CONTINUATION_OPENER_PATTERN.search(stripped):
        return True
    if _CONTINUATION_PHRASE_PATTERN.search(stripped):
        return True
    return False


def _strip_markdown_compact(text: str, max_chars: int) -> str:
    """Strip markdown formatting and return a compact clause/sentence within max_chars."""
    cleaned = _MARKDOWN_LINK_PATTERN.sub(r"\1", text)
    cleaned = _MARKDOWN_HEADING_OR_QUOTE_PATTERN.sub("", cleaned)
    cleaned = _MARKDOWN_DECORATION_PATTERN.sub("", cleaned)
    collapsed = " ".join(cleaned.split())
    if not collapsed:
        return ""
    sentences = _SENTENCE_SPLIT_PATTERN.split(collapsed, maxsplit=1)
    first_sentence = sentences[0].strip() if sentences else collapsed
    if first_sentence and len(first_sentence) <= max_chars:
        return first_sentence
    return _truncate_word_boundary(collapsed, max_chars)


def _select_user_anchor(user_turns: Sequence[ChatTurn]) -> str:
    """Select the most recent substantive anchor from up to 2 prior user turns."""
    if not user_turns:
        return ""
    for candidate in reversed(user_turns[-2:]):
        if len(candidate.content.split()) >= 4 or len(candidate.content) >= 25:
            return _truncate_word_boundary(candidate.content, MAX_ANCHOR_USER_CHARS)
    return _truncate_word_boundary(user_turns[-1].content, MAX_ANCHOR_USER_CHARS)


def build_conversational_retrieval_query(
    question: str,
    history: Sequence[ChatTurn],
) -> str:
    """Build a bounded FAISS retrieval query, keeping standalone questions untouched."""
    cleaned_question = normalize_question(question)
    normalized_history = normalize_chat_history(history)
    if not normalized_history or not is_follow_up_question(cleaned_question):
        return cleaned_question

    user_turns = [turn for turn in normalized_history if turn.role == "user"]
    user_anchor = _select_user_anchor(user_turns)

    assistant_snippet = ""
    last_turn = normalized_history[-1]
    if last_turn.role == "assistant" and not detect_answer_abstention(last_turn.content):
        assistant_snippet = _strip_markdown_compact(
            last_turn.content,
            MAX_ANCHOR_ASSISTANT_CHARS,
        )

    anchor_parts = [part for part in (user_anchor, assistant_snippet) if part]
    if not anchor_parts:
        return _truncate_word_boundary(cleaned_question, MAX_RETRIEVAL_QUERY_CHARS)

    if len(cleaned_question) >= MAX_RETRIEVAL_QUERY_CHARS - 10:
        return _truncate_word_boundary(cleaned_question, MAX_RETRIEVAL_QUERY_CHARS)

    anchor = " | ".join(anchor_parts)
    combined = f"{cleaned_question} — {anchor}"
    return _truncate_word_boundary(combined, MAX_RETRIEVAL_QUERY_CHARS)
