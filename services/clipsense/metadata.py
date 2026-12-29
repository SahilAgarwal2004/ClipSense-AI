"""Best-effort, bounded, untrusted-input-safe YouTube oEmbed metadata service."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Literal
import unicodedata
from urllib.parse import urlsplit

import httpx

from services.clipsense.url_utils import extract_video_id

MetadataAvailabilityStatus = Literal["pending", "available", "partial", "unavailable"]

YOUTUBE_OEMBED_ENDPOINT = "https://www.youtube.com/oembed"
DEFAULT_OEMBED_TIMEOUT_SECONDS = 3.0
MAX_OEMBED_RESPONSE_BYTES = 65_536
MAX_TITLE_CHARS = 240
MAX_CHANNEL_NAME_CHARS = 120
MAX_METADATA_URL_CHARS = 512

ALLOWED_CHANNEL_HOSTS = frozenset(
    {
        "www.youtube.com",
        "youtube.com",
        "m.youtube.com",
        "music.youtube.com",
    }
)
ALLOWED_THUMBNAIL_HOSTS = frozenset(
    {
        "i.ytimg.com",
        "i9.ytimg.com",
        "img.youtube.com",
    }
)


@dataclass(frozen=True)
class VideoMetadata:
    """Validated non-sensitive YouTube video metadata for UI presentation only."""

    metadata_status: MetadataAvailabilityStatus = "unavailable"
    title: str | None = None
    channel_name: str | None = None
    channel_url: str | None = None
    thumbnail_url: str | None = None


def sanitize_metadata_text(value: object, *, max_chars: int) -> str | None:
    """Normalize plain metadata text, removing control chars while preserving Unicode."""
    if not isinstance(value, str):
        return None
    cleaned_chars: list[str] = []
    for ch in value:
        category = unicodedata.category(ch)
        if ch in ("\n", "\r", "\t"):
            cleaned_chars.append(" ")
        elif category.startswith("C"):
            continue
        else:
            cleaned_chars.append(ch)
    collapsed = " ".join("".join(cleaned_chars).split()).strip()
    if not collapsed:
        return None
    if len(collapsed) > max_chars:
        collapsed = collapsed[:max_chars].rstrip()
    return collapsed or None


def validate_metadata_url(
    value: object,
    *,
    allowed_hosts: frozenset[str],
    max_chars: int = MAX_METADATA_URL_CHARS,
) -> str | None:
    """Validate an HTTPS URL strictly against an exact host allowlist without redirects/creds/ports."""
    if not isinstance(value, str):
        return None
    trimmed = value.strip()
    if not trimmed or len(trimmed) > max_chars:
        return None
    if any(unicodedata.category(ch).startswith("C") or ch.isspace() for ch in trimmed):
        return None
    try:
        parsed = urlsplit(trimmed)
        if parsed.scheme.lower() != "https":
            return None
        if parsed.username or parsed.password:
            return None
        if parsed.port is not None:
            return None
        hostname = (parsed.hostname or "").lower()
    except ValueError:
        return None
    if hostname not in allowed_hosts:
        return None
    netloc = hostname
    path = parsed.path or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"https://{netloc}{path}{query}"


def parse_oembed_metadata_payload(payload: object) -> VideoMetadata:
    """Independently validate fields from a decoded JSON object; ignore embed HTML or extras."""
    if not isinstance(payload, dict):
        return VideoMetadata(metadata_status="unavailable")

    title = sanitize_metadata_text(payload.get("title"), max_chars=MAX_TITLE_CHARS)
    channel_name = sanitize_metadata_text(
        payload.get("author_name"), max_chars=MAX_CHANNEL_NAME_CHARS
    )
    channel_url = validate_metadata_url(
        payload.get("author_url"),
        allowed_hosts=ALLOWED_CHANNEL_HOSTS,
    )
    thumbnail_url = validate_metadata_url(
        payload.get("thumbnail_url"),
        allowed_hosts=ALLOWED_THUMBNAIL_HOSTS,
    )

    if title and channel_name and thumbnail_url:
        status: MetadataAvailabilityStatus = "available"
    elif any(field is not None for field in (title, channel_name, channel_url, thumbnail_url)):
        status = "partial"
    else:
        status = "unavailable"

    return VideoMetadata(
        metadata_status=status,
        title=title,
        channel_name=channel_name,
        channel_url=channel_url,
        thumbnail_url=thumbnail_url,
    )


def fetch_video_metadata(
    video_id: str,
    *,
    timeout_seconds: float = DEFAULT_OEMBED_TIMEOUT_SECONDS,
    max_response_bytes: int = MAX_OEMBED_RESPONSE_BYTES,
    transport: httpx.BaseTransport | None = None,
) -> VideoMetadata:
    """Fetch bounded best-effort metadata from YouTube oEmbed using a validated video ID only.

    Never retries, follows redirects, inherits proxy env vars, raises on network errors,
    or forwards unvalidated user URLs.
    """
    try:
        canonical_video_id = extract_video_id(video_id)
    except ValueError:
        return VideoMetadata(metadata_status="unavailable")

    params = {
        "url": f"https://www.youtube.com/watch?v={canonical_video_id}",
        "format": "json",
    }
    active_transport = (
        transport if transport is not None else httpx.HTTPTransport(retries=0)
    )
    owns_transport = transport is None

    try:
        with httpx.Client(
            timeout=timeout_seconds,
            follow_redirects=False,
            trust_env=False,
            transport=active_transport,
        ) as client:
            with client.stream("GET", YOUTUBE_OEMBED_ENDPOINT, params=params) as response:
                if response.status_code != 200:
                    return VideoMetadata(metadata_status="unavailable")
                content_length = response.headers.get("content-length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_response_bytes:
                            return VideoMetadata(metadata_status="unavailable")
                    except ValueError:
                        return VideoMetadata(metadata_status="unavailable")
                collected = bytearray()
                for chunk in response.iter_bytes():
                    collected.extend(chunk)
                    if len(collected) > max_response_bytes:
                        return VideoMetadata(metadata_status="unavailable")
    except (httpx.HTTPError, OSError, ValueError, RuntimeError):
        return VideoMetadata(metadata_status="unavailable")
    finally:
        if owns_transport:
            active_transport.close()

    try:
        decoded = json.loads(bytes(collected).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return VideoMetadata(metadata_status="unavailable")

    return parse_oembed_metadata_payload(decoded)
