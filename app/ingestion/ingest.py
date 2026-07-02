"""
High-level ingestion pipeline:
  load → chunk → embed → store in ChromaDB
"""
from pathlib import Path
from typing import Union

from langchain_core.documents import Document

from app.ingestion.loader import load_file, load_text, load_directory
from app.ingestion.chunker import chunk_documents
from app.retrieval.vector_store import get_vector_store
from app.config import settings


def ingest_file(
    file_path: Union[str, Path],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> int:
    """
    Ingest a single file into ChromaDB.

    Returns:
        Number of chunks stored.
    """
    docs = load_file(file_path)
    return _embed_and_store(docs, chunk_size, chunk_overlap)


def ingest_text(
    text: str,
    source: str = "inline",
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> int:
    """Ingest a raw text string into ChromaDB."""
    docs = load_text(text, source=source)
    return _embed_and_store(docs, chunk_size, chunk_overlap)


def ingest_directory(
    directory: Union[str, Path],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> int:
    """Ingest all supported files in a directory."""
    docs = load_directory(directory)
    return _embed_and_store(docs, chunk_size, chunk_overlap)


def _embed_and_store(
    docs: list[Document],
    chunk_size: int | None,
    chunk_overlap: int | None,
) -> int:
    chunks = chunk_documents(
        docs,
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
    )
    if not chunks:
        return 0

    store = get_vector_store()
    store.add_documents(chunks)
    return len(chunks)
