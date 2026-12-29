"""Text splitting utilities for ClipSense."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from services.clipsense.config import CHUNK_OVERLAP, CHUNK_SIZE


def split_transcript(
    transcript: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split a plain-text transcript into LangChain Document chunks."""
    if not transcript or not transcript.strip():
        raise ValueError("Transcript text must not be empty.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.create_documents([transcript])

