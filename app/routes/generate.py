"""
Valura QA Copilot — generation routes.

All endpoints retrieve RAG context from ChromaDB and generate
strictly-formatted, ClickUp / Jira-ready QA artefacts.

Endpoints
---------
POST /generate/test-cases       → Template 1: ClickUp test case
POST /generate/bug-report       → Template 2: ClickUp / Jira bug report
POST /generate/test-scenarios   → Template 3: Test scenario analysis
POST /generate/clickup-task     → Template 5: ClickUp task export
"""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.retrieval.retriever import retrieve, format_context
from app.prompts.builder import (
    build_test_case_messages,
    build_bug_report_messages,
    build_test_scenario_messages,
    build_clickup_task_messages,
)
from app.llm.client import get_llm_client

router = APIRouter(prefix="/generate", tags=["Generation"])


# ---------------------------------------------------------------------------
# Shared retrieval option fields — mixed into every request model
# ---------------------------------------------------------------------------

class _RetrievalOptions(BaseModel):
    top_k: int = Field(default=5, ge=1, le=20, description="Number of context chunks to retrieve")
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="Minimum relevance score")
    hybrid: bool | None = Field(default=None, description="Override hybrid retrieval for this request")
    rerank: bool | None = Field(default=None, description="Override cross-encoder re-ranking for this request")


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class TestCaseRequest(_RetrievalOptions):
    feature: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Feature or scenario description to generate test cases for",
    )


class BugReportRequest(_RetrievalOptions):
    description: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Bug description",
    )


class TestScenarioRequest(_RetrievalOptions):
    feature: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Feature or module to analyse scenarios for",
    )


class ClickUpTaskRequest(_RetrievalOptions):
    request: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Task description or QA request to convert into a ClickUp task",
    )


class GenerationResponse(BaseModel):
    result: str = Field(description="LLM-generated artefact (test case, bug report, etc.)")
    sources: list[str] = Field(description="Document sources used as RAG context")
    context_used: bool = Field(description="Whether RAG context was available and used")


# ---------------------------------------------------------------------------
# Internal helper — retrieval + LLM call
# ---------------------------------------------------------------------------

async def _retrieve_and_generate(
    query: str,
    messages_fn,
    req: _RetrievalOptions,
    **msg_kwargs,
) -> GenerationResponse:
    """
    Shared pipeline:
      1. Retrieve relevant chunks from ChromaDB
      2. Format context string
      3. Build message list using the appropriate template builder
      4. Call LLM and return structured response
    """
    chunks = retrieve(
        query=query,
        top_k=req.top_k,
        score_threshold=req.score_threshold,
        normalize=settings.retrieval_normalize_query,
        hybrid=req.hybrid if req.hybrid is not None else settings.retrieval_hybrid,
        rerank=req.rerank if req.rerank is not None else settings.retrieval_rerank,
    )

    context = format_context(chunks)
    context_used = bool(chunks)

    messages = messages_fn(context=context, **msg_kwargs)

    llm = get_llm_client()
    try:
        result = await llm.complete(messages)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM error: {exc}") from exc

    return GenerationResponse(
        result=result,
        sources=sorted({c.source for c in chunks}),
        context_used=context_used,
    )


# ---------------------------------------------------------------------------
# Endpoint 1 — Test Case Generation  (Template 1)
# ---------------------------------------------------------------------------

@router.post(
    "/test-cases",
    response_model=GenerationResponse,
    summary="Generate ClickUp-standard test cases",
    description=(
        "Retrieves relevant context from the Valura knowledge base and generates "
        "one or more test cases in the locked ClickUp template format. "
        "Fields: Title, Description, Steps, Expected Result, Actual Result, "
        "Test Data, Priority, Type."
    ),
)
async def generate_test_cases(request: TestCaseRequest) -> GenerationResponse:
    return await _retrieve_and_generate(
        query=request.feature,
        messages_fn=build_test_case_messages,
        req=request,
        feature=request.feature,
    )


# ---------------------------------------------------------------------------
# Endpoint 2 — Bug Report Generation  (Template 2)
# ---------------------------------------------------------------------------

@router.post(
    "/bug-report",
    response_model=GenerationResponse,
    summary="Generate a ClickUp / Jira bug report",
    description=(
        "Retrieves relevant context and generates a structured bug report. "
        "Fields: Title, Description, Environment, Steps, Expected Result, "
        "Actual Result, Issue Type. Severity and Priority follow locked enum values."
    ),
)
async def generate_bug_report(request: BugReportRequest) -> GenerationResponse:
    return await _retrieve_and_generate(
        query=request.description,
        messages_fn=build_bug_report_messages,
        req=request,
        description=request.description,
    )


# ---------------------------------------------------------------------------
# Endpoint 3 — Test Scenario Analysis  (Template 3)
# ---------------------------------------------------------------------------

@router.post(
    "/test-scenarios",
    response_model=GenerationResponse,
    summary="Generate a full test scenario analysis",
    description=(
        "Retrieves relevant context and generates a four-category test scenario "
        "analysis: Positive Scenarios, Negative Scenarios, Edge Cases, "
        "Boundary Conditions. All four categories are mandatory."
    ),
)
async def generate_test_scenarios(request: TestScenarioRequest) -> GenerationResponse:
    return await _retrieve_and_generate(
        query=request.feature,
        messages_fn=build_test_scenario_messages,
        req=request,
        feature=request.feature,
    )


# ---------------------------------------------------------------------------
# Endpoint 4 — ClickUp Task Export  (Template 5)
# ---------------------------------------------------------------------------

@router.post(
    "/clickup-task",
    response_model=GenerationResponse,
    summary="Generate a ClickUp task from a QA request",
    description=(
        "Converts a natural-language QA request into the ClickUp task export "
        "format. Fields: Task Title, Description, Steps, Expected Result, "
        "Actual Result, Issue Type, Priority, Tags."
    ),
)
async def generate_clickup_task(request: ClickUpTaskRequest) -> GenerationResponse:
    return await _retrieve_and_generate(
        query=request.request,
        messages_fn=build_clickup_task_messages,
        req=request,
        request=request.request,
    )
