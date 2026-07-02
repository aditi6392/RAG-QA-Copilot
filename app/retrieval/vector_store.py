"""
ChromaDB vector store wrapper.
Provides a singleton Chroma instance shared across the application.
"""
from functools import lru_cache

from langchain_chroma import Chroma

from app.config import settings
from app.ingestion.embedder import get_embeddings


@lru_cache(maxsize=1)
def get_vector_store() -> Chroma:
    """
    Return a cached Chroma vector store instance.
    The store is persisted to disk at CHROMA_PERSIST_DIR.
    """
    embeddings = get_embeddings()
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embeddings,
        persist_directory=settings.chroma_persist_dir,
    )


def reset_vector_store() -> None:
    """
    Delete all documents from the collection.
    Useful for re-ingestion or testing.
    """
    store = get_vector_store()
    store.delete_collection()
    # Clear the lru_cache so the next call recreates the collection
    get_vector_store.cache_clear()
