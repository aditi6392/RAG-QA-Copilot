"""
Shared pytest fixtures for the Valura QA Copilot test suite.

Design principles:
- No real API keys required — all LLM and ChromaDB calls are mocked.
- Each test gets a fresh, isolated state via fixtures.
- Fixtures are minimal — tests should be readable without reading conftest.
"""
from __future__ import annotations

import os
import pytest

from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.documents import Document

from app.retrieval.retriever import RetrievedChunk


# ---------------------------------------------------------------------------
# Environment — set dummy keys so Settings validation passes
# ---------------------------------------------------------------------------

os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key-for-unit-tests")
os.environ.setdefault("LLM_PROVIDER", "openai")


# ---------------------------------------------------------------------------
# Canonical chunk fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sip_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        content=(
            "SIP (Systematic Investment Plan) in the Valura system allows users "
            "to invest a fixed amount periodically in mutual funds. "
            "It supports monthly, quarterly, and weekly frequencies."
        ),
        source="valura_sip_guide.pdf",
        score=0.91,
    )


@pytest.fixture
def mutual_fund_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        content=(
            "Mutual Funds in Valura aggregate capital from multiple investors "
            "and invest in diversified portfolios. Unlike SIP, lump-sum "
            "investments are also supported."
        ),
        source="valura_mutual_funds.pdf",
        score=0.85,
    )


@pytest.fixture
def login_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        content=(
            "The Valura login module authenticates users via email and password. "
            "On three failed attempts the account is locked for 15 minutes. "
            "Password reset is available via OTP sent to the registered email."
        ),
        source="valura_auth_spec.pdf",
        score=0.88,
    )


@pytest.fixture
def low_score_chunk() -> RetrievedChunk:
    """A chunk that should be filtered out by the score threshold."""
    return RetrievedChunk(
        content="Some vaguely related content that scored low.",
        source="irrelevant_doc.pdf",
        score=0.15,
    )


@pytest.fixture
def noise_chunk() -> RetrievedChunk:
    """A chunk that should be rejected by _is_meaningful()."""
    return RetrievedChunk(
        content="— 42 —",
        source="page_number.pdf",
        score=0.80,
    )


@pytest.fixture
def duplicate_chunk(sip_chunk) -> RetrievedChunk:
    """A near-duplicate of sip_chunk — same first 200 chars, different score."""
    return RetrievedChunk(
        content=sip_chunk.content + " (duplicate paragraph)",
        source="valura_sip_guide_v2.pdf",
        score=0.90,
    )


@pytest.fixture
def multi_chunks(sip_chunk, mutual_fund_chunk, login_chunk) -> list[RetrievedChunk]:
    return [sip_chunk, mutual_fund_chunk, login_chunk]


# ---------------------------------------------------------------------------
# Mock LLM response
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_llm_complete():
    """Patches the LLM client's complete() method. Returns an AsyncMock."""
    with patch("app.llm.client.get_llm_client") as mock_factory:
        client = MagicMock()
        client.complete = AsyncMock(return_value="__LLM_RESPONSE__")
        mock_factory.return_value = client
        yield client


# ---------------------------------------------------------------------------
# Mock vector store
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_vector_store():
    """Patches get_vector_store() so no real ChromaDB connection is made."""
    with patch("app.retrieval.retriever.get_vector_store") as mock:
        store = MagicMock()
        mock.return_value = store
        yield store


# ---------------------------------------------------------------------------
# FastAPI test client
# ---------------------------------------------------------------------------

@pytest.fixture
def api_client():
    """
    Returns a Starlette TestClient for end-to-end route testing.
    LLM and vector store are NOT mocked here — patch per test as needed.
    """
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app, raise_server_exceptions=True)
