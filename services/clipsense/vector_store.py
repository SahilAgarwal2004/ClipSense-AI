"""FAISS vector store creation and credential-detached retrieval helpers for ClipSense."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NoReturn

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from services.clipsense.config import RETRIEVER_K
from services.clipsense.errors import (
    GEMINI_API_EXCEPTIONS,
    GeminiAPIError,
    extract_secret_values,
    to_gemini_api_error,
)


class DetachedEmbeddingError(RuntimeError):
    """Raised if an implicit embedding call is attempted on a credential-detached FAISS index."""


class _DetachedEmbeddingGuard:
    """Inert placeholder preventing implicit credential-bearing embedding calls on retained FAISS indexes."""

    def _raise_detached(self) -> NoReturn:
        raise DetachedEmbeddingError(
            "This FAISS vector store is detached from ingestion embedding credentials. "
            "Supply an explicit operation-local Embeddings client for query retrieval."
        )

    def __call__(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        self._raise_detached()

    def embed_query(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        self._raise_detached()

    def embed_documents(self, *_args: Any, **_kwargs: Any) -> NoReturn:
        self._raise_detached()

    def __repr__(self) -> str:
        return "_DetachedEmbeddingGuard()"


def detach_vector_store_embeddings(vector_store: Any) -> Any:
    """Remove any retained embedding client/credential reference from a FAISS vector store."""
    if hasattr(vector_store, "embedding_function"):
        vector_store.embedding_function = _DetachedEmbeddingGuard()
    return vector_store


def embed_query_vector(
    query: str,
    embeddings: Embeddings,
    *,
    before_embedding_dispatch: Callable[[], None] | None = None,
    extra_secrets: Sequence[str] = (),
) -> list[float]:
    """Embed a retrieval query using an explicitly supplied operation-local Embeddings client."""
    if embeddings is None:
        raise ValueError("Explicit operation-local embeddings instance is required for query retrieval.")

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
    if before_embedding_dispatch is not None:
        before_embedding_dispatch()
    try:
        return [float(x) for x in embeddings.embed_query(query)]
    except GeminiAPIError:
        raise
    except GEMINI_API_EXCEPTIONS as exc:
        raise to_gemini_api_error(exc, "retrieval", secrets) from exc


def similarity_search_with_embeddings(
    vector_store: FAISS,
    query: str,
    *,
    embeddings: Embeddings,
    k: int = RETRIEVER_K,
    before_embedding_dispatch: Callable[[], None] | None = None,
    extra_secrets: Sequence[str] = (),
) -> list[Document]:
    """Retrieve top-k documents using an explicit operation-local Embeddings client and vector search."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    query_vector = embed_query_vector(
        query,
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
        return list(vector_store.similarity_search_by_vector(query_vector, k=k))
    except GeminiAPIError:
        raise
    except GEMINI_API_EXCEPTIONS as exc:
        raise to_gemini_api_error(exc, "retrieval", secrets) from exc


def create_vector_store(
    documents: list[Document],
    embeddings: Embeddings,
) -> FAISS:
    """Build an in-memory FAISS vector store from LangChain documents."""
    if not documents:
        raise ValueError("Cannot build a FAISS vector store from an empty document list.")

    secrets = extract_secret_values(
        getattr(embeddings, "google_api_key", None),
        getattr(embeddings, "api_key", None),
    )
    try:
        return FAISS.from_documents(documents, embeddings)
    except GEMINI_API_EXCEPTIONS as exc:
        raise to_gemini_api_error(exc, "embedding generation", secrets) from exc

