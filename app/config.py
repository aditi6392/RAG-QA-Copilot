"""
Central configuration loaded from environment variables / .env file.

Usage:
    from app.config import settings
    settings.openai_api_key.get_secret_value()

Never import secrets directly — always go through this module.
"""
from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Silently ignore extra keys in .env so adding new vars never breaks startup
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────────────────
    app_title: str = "QA Copilot"
    app_version: str = "1.0.0"
    debug: bool = False

    # ── LLM provider ─────────────────────────────────────────────────────
    # Set LLM_PROVIDER=openai  OR  LLM_PROVIDER=gemini  in .env
    llm_provider: Literal["openai", "gemini"] = "openai"

    # ── OpenAI ───────────────────────────────────────────────────────────
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = "gpt-4o"
    openai_embedding_model: str = "text-embedding-3-small"

    # ── Gemini ───────────────────────────────────────────────────────────
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    # ── ChromaDB ─────────────────────────────────────────────────────────
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "qa_copilot"

    # ── Chunking ─────────────────────────────────────────────────────────
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # ── Retrieval ─────────────────────────────────────────────────────────
    retrieval_top_k: int = 5
    retrieval_score_threshold: float = 0.3

    # ── Optional retrieval enhancements ──────────────────────────────────
    retrieval_normalize_query: bool = True
    retrieval_hybrid: bool = False
    retrieval_rerank: bool = False

    # ── Startup validation ────────────────────────────────────────────────
    @model_validator(mode="after")
    def _require_active_provider_key(self) -> "Settings":
        """
        Raise a clear error at startup — not buried in a 502 at request time —
        if the selected provider's API key is missing.

        The opposite provider's key is allowed to be empty so you can switch
        between OpenAI and Gemini by changing only LLM_PROVIDER without
        having to juggle two sets of keys.
        """
        if self.llm_provider == "openai":
            if not self.openai_api_key.get_secret_value().strip():
                raise ValueError(
                    "\n\n"
                    "  ❌  OPENAI_API_KEY is not set.\n"
                    "  Set it in your .env file:\n"
                    "      OPENAI_API_KEY=sk-...\n"
                    "  Or switch provider:  LLM_PROVIDER=gemini\n"
                )
        elif self.llm_provider == "gemini":
            if not self.gemini_api_key.get_secret_value().strip():
                raise ValueError(
                    "\n\n"
                    "  ❌  GEMINI_API_KEY is not set.\n"
                    "  Set it in your .env file:\n"
                    "      GEMINI_API_KEY=AIza...\n"
                    "  Or switch provider:  LLM_PROVIDER=openai\n"
                )
        return self


settings = Settings()
