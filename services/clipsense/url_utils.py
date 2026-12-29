"""YouTube URL parsing and video ID validation utilities for ClipSense."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
_ALLOWED_SCHEMES = frozenset({"http", "https"})
_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
    }
)
_NOCOOKIE_HOSTS = frozenset({"youtube-nocookie.com", "www.youtube-nocookie.com"})
_SHORT_HOSTS = frozenset({"youtu.be"})
_PATH_PREFIX_ROUTES = frozenset({"shorts", "embed", "live"})


def is_valid_video_id(video_id: str) -> bool:
    """Return True when ``video_id`` is a syntactically valid 11-character YouTube ID."""
    return isinstance(video_id, str) and bool(_VIDEO_ID_PATTERN.fullmatch(video_id))


def extract_video_id(url_or_id: str) -> str:
    """Extract and validate a canonical 11-character YouTube video ID.

    Accepts a raw 11-character YouTube video ID or standard ``http(s)`` YouTube
    URLs (``watch``, ``youtu.be``, ``shorts``, ``embed``, and ``live``). Rejects
    malformed URLs, unsupported domains, missing IDs, and invalid ID formats.
    """
    if not isinstance(url_or_id, str):
        raise ValueError("YouTube URL or video ID must be a string.")

    cleaned = url_or_id.strip()
    if not cleaned:
        raise ValueError("YouTube URL or video ID must not be empty.")

    if _VIDEO_ID_PATTERN.fullmatch(cleaned):
        return cleaned

    parsed = urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(
            "Invalid YouTube URL or video ID: expected a valid 11-character video ID "
            "or an http(s) YouTube URL."
        )

    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Invalid YouTube URL: embedded credentials are not allowed.")

    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError("Invalid YouTube URL: missing host.")

    # Accessing parsed.port validates that any port segment is a legal integer.
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid YouTube URL: malformed port.") from exc

    segments = [segment for segment in parsed.path.split("/") if segment]
    candidate: str | None = None

    if hostname in _SHORT_HOSTS:
        if len(segments) == 1:
            candidate = segments[0]
    elif hostname in _YOUTUBE_HOSTS:
        if segments == ["watch"]:
            query_values = parse_qs(parsed.query, keep_blank_values=True).get("v")
            if not query_values:
                raise ValueError("YouTube URL is missing the 'v' video ID parameter.")
            if len(query_values) > 1 and len(set(query_values)) > 1:
                raise ValueError("YouTube URL contains conflicting 'v' video IDs.")
            candidate = query_values[0]
        elif len(segments) == 2 and segments[0] in _PATH_PREFIX_ROUTES:
            candidate = segments[1]
    elif hostname in _NOCOOKIE_HOSTS:
        if len(segments) == 2 and segments[0] == "embed":
            candidate = segments[1]
    else:
        raise ValueError(f"Unsupported YouTube domain: '{hostname}'.")

    if not candidate:
        raise ValueError("Could not extract a YouTube video ID from the provided URL.")

    if not _VIDEO_ID_PATTERN.fullmatch(candidate):
        raise ValueError(
            f"Invalid YouTube video ID '{candidate}': expected 11 characters matching "
            "[A-Za-z0-9_-]."
        )

    return candidate
