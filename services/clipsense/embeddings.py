"""Embedding model initialization for ClipSense."""

from __future__ import annotations

import math
from typing import Self
from urllib.parse import urlsplit

from google.genai import Client as GenAIClient
from google.genai.types import HttpOptions
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import get_user_agent
from pydantic import SecretStr, model_validator

from services.clipsense.config import ConfigurationError, EMBEDDING_MODEL, REQUEST_TIMEOUT

_ORIG_GOOGLE_EMBEDDINGS = GoogleGenerativeAIEmbeddings
_DEVELOPER_API_HOST = "generativelanguage.googleapis.com"


def _assert_developer_api_embedding_client(
    embeddings: object,
    *,
    expected_api_key: str | None,
) -> None:
    """Fail closed unless embeddings target Gemini Developer API with the selected key."""
    use_vertexai = getattr(embeddings, "_use_vertexai", None)
    client = getattr(embeddings, "client", None)
    api_client = getattr(client, "_api_client", None)
    http_options = getattr(api_client, "_http_options", None)
    base_url = getattr(http_options, "base_url", None)
    parsed = urlsplit(str(base_url or ""))
    headers = getattr(http_options, "headers", None) or {}
    raw_expected = (
        expected_api_key
        if expected_api_key is not None
        else (
            embeddings.google_api_key.get_secret_value()  # type: ignore[attr-defined]
            if isinstance(getattr(embeddings, "google_api_key", None), SecretStr)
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
        from services.clipsense.qa_chain import close_operation_client_sync

        close_operation_client_sync(embeddings, suppress_errors=True)
        raise ConfigurationError(
            "Failed to establish Gemini Developer API backend safely for embeddings."
        )


class _DeveloperApiGoogleEmbeddings(GoogleGenerativeAIEmbeddings):
    """Forces vertexai=False directly on google.genai.Client without mutating os.environ."""

    @model_validator(mode="after")
    def _initialize_client(self) -> Self:
        if isinstance(self.google_api_key, SecretStr):
            google_api_key: str | None = self.google_api_key.get_secret_value()
        else:
            google_api_key = self.google_api_key

        if not google_api_key or not google_api_key.strip():
            raise ValueError(
                "API key required for Gemini Developer API. Provide api_key "
                "parameter or set GOOGLE_API_KEY/GEMINI_API_KEY environment variable."
            )

        _, user_agent = get_user_agent("GoogleGenerativeAIEmbeddings")
        headers = {"user-agent": user_agent}
        if self.additional_headers:
            headers.update(self.additional_headers)

        http_options = HttpOptions(
            base_url=self.base_url,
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
        return self


def create_embeddings(
    model: str = EMBEDDING_MODEL,
    api_key: str | None = None,
    timeout: float = REQUEST_TIMEOUT,
) -> GoogleGenerativeAIEmbeddings:
    """Initialize the Google Gemini embedding model on the Gemini Developer API backend."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite number greater than 0.")
    if api_key is not None and not api_key.strip():
        raise ValueError("API key required for Gemini Developer API.")

    client_args = {"timeout": float(timeout)}
    if GoogleGenerativeAIEmbeddings is not _ORIG_GOOGLE_EMBEDDINGS:
        if api_key is not None:
            return GoogleGenerativeAIEmbeddings(
                model=model,
                api_key=SecretStr(api_key),
                client_args=client_args,
            )
        return GoogleGenerativeAIEmbeddings(model=model, client_args=client_args)

    if api_key is not None:
        emb = _DeveloperApiGoogleEmbeddings(
            model=model,
            api_key=SecretStr(api_key),
            vertexai=False,
            client_args=client_args,
        )
    else:
        emb = _DeveloperApiGoogleEmbeddings(
            model=model,
            vertexai=False,
            client_args=client_args,
        )
    _assert_developer_api_embedding_client(emb, expected_api_key=api_key)
    return emb
