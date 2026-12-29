"""Retriever creation and credential-detached retrieval helpers for ClipSense."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever

from services.clipsense.config import RETRIEVER_K, RETRIEVER_SEARCH_TYPE
from services.clipsense.vector_store import similarity_search_with_embeddings


@dataclass(frozen=True)
class RetrievalConfig:
    """Credential-free retrieval parameters retained by a decoupled pipeline."""

    search_type: str = RETRIEVER_SEARCH_TYPE
    k: int = RETRIEVER_K

    def __post_init__(self) -> None:
        if not isinstance(self.search_type, str) or not self.search_type.strip():
            raise ValueError("search_type must be a non-empty string.")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or self.k < 1:
            raise ValueError("k must be a positive integer.")


def create_retriever(
    vector_store: FAISS,
    search_type: str = RETRIEVER_SEARCH_TYPE,
    k: int = RETRIEVER_K,
) -> VectorStoreRetriever:
    """Create a similarity-based retriever over the FAISS vector store."""
    return vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k},
    )


def retrieve_with_embeddings(
    vector_store: FAISS | Any,
    query: str,
    *,
    embeddings: Embeddings,
    config: RetrievalConfig | None = None,
    before_embedding_dispatch: Callable[[], None] | None = None,
    extra_secrets: Sequence[str] = (),
) -> list[Document]:
    """Perform explicit similarity retrieval using an operation-local Embeddings client."""
    active_cfg = config if config is not None else RetrievalConfig()
    if active_cfg.search_type != RETRIEVER_SEARCH_TYPE:
        raise ValueError(f"Unsupported retriever search_type: {active_cfg.search_type!r}")
    return similarity_search_with_embeddings(
        vector_store,
        query,
        embeddings=embeddings,
        k=active_cfg.k,
        before_embedding_dispatch=before_embedding_dispatch,
        extra_secrets=extra_secrets,
    )

