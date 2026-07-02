"""
Embedding model factory — returns the correct LangChain embeddings object
based on the configured LLM provider.
"""
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from app.config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> Embeddings:
    """
    Return a cached embeddings instance for the configured provider.
    Called once at startup and reused throughout the application lifetime.
    """
    provider = settings.llm_provider.lower()

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key.get_secret_value(),
        )

    elif provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.gemini_api_key.get_secret_value(),
        )

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. Choose 'openai' or 'gemini'."
        )
