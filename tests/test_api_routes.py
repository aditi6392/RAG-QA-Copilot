"""
TC-API-* — End-to-end API route tests using FastAPI TestClient.

All LLM and ChromaDB calls are mocked so tests run without credentials.
These tests validate HTTP contracts, request validation, and response schemas.

Covers:
  TC-API-01  GET /health returns 200 with provider and collection fields
  TC-API-02  POST /chat/ with valid question returns 200 and answer field
  TC-API-03  POST /chat/ with empty question returns 422
  TC-API-04  POST /chat/ use_rag=false bypasses retrieval
  TC-API-05  POST /chat/stream returns 200 with text/event-stream content type
  TC-API-06  POST /ingest/text with valid text returns 200 and chunks_stored > 0
  TC-API-07  POST /ingest/text with empty text returns 422
  TC-API-08  DELETE /ingest/reset returns 200
  TC-API-09  POST /generate/test-cases returns 200 with result and sources
  TC-API-10  POST /generate/bug-report returns 200 with result and sources
  TC-API-11  POST /generate/test-scenarios returns 200 with result and sources
  TC-API-12  POST /generate/clickup-task returns 200 with result and sources
  TC-API-13  POST /generate/test-cases with empty feature returns 422
  TC-API-14  context_used flag is false when no chunks retrieved
  TC-API-15  context_used flag is true when chunks are retrieved
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient

from app.retrieval.retriever import RetrievedChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mock_retrieve_one_chunk():
    """Patch retrieve() to return one realistic chunk."""
    chunk = RetrievedChunk(
        content="SIP in Valura allows periodic investments in mutual funds monthly.",
        source="valura_sip_guide.pdf",
        score=0.88,
    )
    return patch("app.retrieval.retriever.get_vector_store", return_value=MagicMock(
        similarity_search_with_relevance_scores=MagicMock(
            return_value=[
                (MagicMock(
                    page_content=chunk.content,
                    metadata={"source": chunk.source},
                ), 0.88)
            ]
        )
    ))


def _mock_retrieve_empty():
    """Patch retrieve() to return no chunks (empty DB scenario)."""
    return patch("app.retrieval.retriever.get_vector_store", return_value=MagicMock(
        similarity_search_with_relevance_scores=MagicMock(return_value=[])
    ))


def _mock_llm(response: str = "Mocked LLM response for test."):
    """Patch get_llm_client() to return an async mock."""
    client = MagicMock()
    client.complete = AsyncMock(return_value=response)

    async def _stream_gen(messages):
        for token in response.split():
            yield token + " "

    client.stream = _stream_gen
    return patch("app.llm.client.get_llm_client", return_value=client)


# ---------------------------------------------------------------------------
# Fixture: authenticated TestClient with mocked LLM + store
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    from app.main import app
    return TestClient(app, raise_server_exceptions=False)


# ===========================================================================
# TC-API-01  Health check
# ===========================================================================

class TestHealthRoute:

    def test_health_returns_200(self, client):
        """TC-API-01: GET /health returns 200 OK."""
        resp = client.get("/health")
        assert resp.status_code == 200

    def test_health_contains_provider_field(self, client):
        data = client.get("/health").json()
        assert "provider" in data

    def test_health_contains_collection_field(self, client):
        data = client.get("/health").json()
        assert "collection" in data

    def test_health_status_is_ok(self, client):
        data = client.get("/health").json()
        assert data["status"] == "ok"


# ===========================================================================
# TC-API-02 … TC-API-05  Chat routes
# ===========================================================================

class TestChatRoutes:

    def test_chat_returns_200_with_answer(self, client):
        """TC-API-02: POST /chat/ with valid question returns answer."""
        with _mock_retrieve_one_chunk(), _mock_llm("SIP is a periodic investment plan."):
            resp = client.post("/chat/", json={"question": "What is SIP in Valura?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "answer" in data
        assert "question" in data
        assert "sources" in data

    def test_chat_empty_question_returns_422(self, client):
        """TC-API-03: Empty question string fails request validation."""
        resp = client.post("/chat/", json={"question": ""})
        assert resp.status_code == 422

    def test_chat_no_rag_bypasses_retrieval(self, client):
        """TC-API-04: use_rag=false should not call the vector store."""
        with _mock_retrieve_empty() as mock_store, _mock_llm("General QA answer."):
            resp = client.post("/chat/", json={
                "question": "What is test case priority?",
                "use_rag": False,
            })
        assert resp.status_code == 200
        # When use_rag=False, sources must be empty
        assert resp.json()["sources"] == []

    def test_chat_stream_returns_event_stream(self, client):
        """TC-API-05: POST /chat/stream returns text/event-stream content type."""
        with _mock_retrieve_one_chunk(), _mock_llm("Streaming answer token."):
            resp = client.post("/chat/stream", json={
                "question": "Explain SIP",
            })
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")

    def test_chat_question_too_long_returns_422(self, client):
        resp = client.post("/chat/", json={"question": "x" * 2001})
        assert resp.status_code == 422

    def test_chat_response_includes_sources_when_rag_used(self, client):
        with _mock_retrieve_one_chunk(), _mock_llm("SIP answer."):
            resp = client.post("/chat/", json={"question": "What is SIP?"})
        data = resp.json()
        assert isinstance(data["sources"], list)


# ===========================================================================
# TC-API-06 … TC-API-08  Ingestion routes
# ===========================================================================

class TestIngestionRoutes:

    def test_ingest_text_returns_200_and_chunk_count(self, client):
        """TC-API-06: POST /ingest/text returns chunks_stored > 0."""
        with patch("app.routes.ingest.ingest_text", return_value=3) as mock_ingest:
            resp = client.post("/ingest/text", json={
                "text": "The Valura platform allows SIP investments in mutual funds.",
                "source": "test_doc",
            })
        assert resp.status_code == 200
        data = resp.json()
        assert "chunks_stored" in data
        assert data["chunks_stored"] == 3

    def test_ingest_empty_text_returns_422(self, client):
        """TC-API-07: Whitespace-only text body is rejected at the route level."""
        resp = client.post("/ingest/text", json={"text": "   "})
        assert resp.status_code == 422

    def test_ingest_reset_returns_200(self, client):
        """TC-API-08: DELETE /ingest/reset returns 200."""
        with patch("app.routes.ingest.reset_vector_store"):
            resp = client.delete("/ingest/reset")
        assert resp.status_code == 200

    def test_ingest_file_unsupported_type_returns_415(self, client):
        resp = client.post(
            "/ingest/file",
            files={"file": ("report.xlsx", b"fake content", "application/vnd.ms-excel")},
        )
        assert resp.status_code == 415


# ===========================================================================
# TC-API-09 … TC-API-15  Generation routes
# ===========================================================================

class TestGenerationRoutes:

    def _post_and_assert(self, client, path: str, body: dict, llm_resp: str = "LLM output."):
        with _mock_retrieve_one_chunk(), _mock_llm(llm_resp):
            resp = client.post(path, json=body)
        assert resp.status_code == 200, f"{path} returned {resp.status_code}: {resp.text}"
        data = resp.json()
        assert "result" in data
        assert "sources" in data
        assert "context_used" in data
        return data

    def test_generate_test_cases_returns_200(self, client):
        """TC-API-09: POST /generate/test-cases returns result and sources."""
        self._post_and_assert(
            client, "/generate/test-cases",
            {"feature": "User login with email and password"},
        )

    def test_generate_bug_report_returns_200(self, client):
        """TC-API-10: POST /generate/bug-report returns result and sources."""
        self._post_and_assert(
            client, "/generate/bug-report",
            {"description": "Login fails when correct password is entered"},
        )

    def test_generate_test_scenarios_returns_200(self, client):
        """TC-API-11: POST /generate/test-scenarios returns result and sources."""
        self._post_and_assert(
            client, "/generate/test-scenarios",
            {"feature": "Payment gateway integration"},
        )

    def test_generate_clickup_task_returns_200(self, client):
        """TC-API-12: POST /generate/clickup-task returns result and sources."""
        self._post_and_assert(
            client, "/generate/clickup-task",
            {"request": "Create smoke test for login"},
        )

    def test_generate_test_cases_empty_feature_returns_422(self, client):
        """TC-API-13: Empty feature string fails request validation."""
        resp = client.post("/generate/test-cases", json={"feature": ""})
        assert resp.status_code == 422

    def test_context_used_false_when_no_chunks(self, client):
        """TC-API-14: context_used is False when retrieve returns no chunks."""
        with _mock_retrieve_empty(), _mock_llm("No context answer."):
            resp = client.post("/generate/test-cases", json={
                "feature": "Quantum computing in Valura",
            })
        assert resp.status_code == 200
        assert resp.json()["context_used"] is False

    def test_context_used_true_when_chunks_returned(self, client):
        """TC-API-15: context_used is True when retrieve returns chunks."""
        data = self._post_and_assert(
            client, "/generate/test-cases",
            {"feature": "User login"},
        )
        assert data["context_used"] is True

    def test_sources_list_is_sorted(self, client):
        """sources field in response is a sorted list."""
        data = self._post_and_assert(
            client, "/generate/test-cases",
            {"feature": "Login"},
        )
        sources = data["sources"]
        assert sources == sorted(sources)

    @pytest.mark.parametrize("path,body", [
        ("/generate/test-cases",    {"feature": "x" * 2001}),
        ("/generate/bug-report",    {"description": "x" * 2001}),
        ("/generate/test-scenarios",{"feature": "x" * 2001}),
        ("/generate/clickup-task",  {"request": "x" * 2001}),
    ])
    def test_oversized_input_returns_422(self, client, path, body):
        """Inputs exceeding max_length=2000 are rejected with 422."""
        resp = client.post(path, json=body)
        assert resp.status_code == 422
