"""
Chat routes — RAG-powered Q&A with intent detection, memory, and streaming.

Endpoints
---------
POST   /chat                       -> Auto-detects intent, applies correct template
POST   /chat/stream                -> Same pipeline, SSE streaming
DELETE /chat/memory/{session_id}   -> Clear session history
POST   /chat/                      -> Advanced Q&A with per-request overrides
"""
from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.retrieval.retriever import retrieve, format_context, FALLBACK_MESSAGE
from app.prompts.builder import (
    build_rag_messages,
    build_chat_messages,
    Message,
)
from app.prompts.intent import (
    detect_intent,
    build_messages_for_intent,
    extract_answer_for_intent,
    Intent,
    IntentResult,
)
from app.memory.session import (
    get_history,
    add_turn,
    clear_session,
    get_turn_count,
)
from app.llm.client import get_llm_client, FALLBACK_RESPONSE

logger = logging.getLogger("valura.chat")

router = APIRouter(prefix="/chat", tags=["Chat"])


# ===========================================================================
# Schemas
# ===========================================================================

class HistoryMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=2000)


class ChatbotRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000,
                       description="Current user question",
                       examples=["What is the login flow in Valura?"])
    session_id: str = Field(default="",
                            description="Session ID for memory. Leave empty to auto-generate.")
    history: list[HistoryMessage] = Field(default=[], max_length=20,
                                          description="Optional client-managed history override.")
    top_k: int = Field(default=5, ge=1, le=20, description="Top-K retrieval chunks")
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0, description="Min relevance score")


class ChatbotResponse(BaseModel):
    answer: str
    context_used: str
    query: str
    session_id: str
    turn_count: int
    intent: str       # test_case / bug_report / scenario / clickup_task / qa_answer
    intent_label: str # human-readable label


# ===========================================================================
# Internal helpers
# ===========================================================================

def _resolve_session(request: ChatbotRequest) -> tuple[str, list[Message]]:
    session_id = request.session_id.strip() or str(uuid.uuid4())
    if request.history:
        history: list[Message] = [{"role": m.role, "content": m.content}
                                   for m in request.history]
    else:
        history = get_history(session_id)
    return session_id, history


def _build_pipeline(
    query: str,
    top_k: int,
    score_threshold: float,
    history: list[Message],
) -> tuple[list[Message], str, bool, IntentResult]:
    """Intent detection -> retrieval (with error guard) -> message assembly."""
    intent_result = detect_intent(query)
    logger.info("intent_detected", extra={
        "query": query[:100],
        "intent": intent_result.intent.value,
        "confidence": intent_result.confidence,
    })

    try:
        chunks = retrieve(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            normalize=settings.retrieval_normalize_query,
            hybrid=settings.retrieval_hybrid,
            rerank=settings.retrieval_rerank,
        )
    except Exception as exc:
        logger.error("retrieval_error", extra={"error": str(exc)[:200], "query": query[:100]})
        chunks = []

    context = format_context(chunks)
    has_context = bool(chunks)
    logger.info("retrieval_done", extra={
        "chunks": len(chunks), "has_context": has_context, "query": query[:100]
    })

    messages = build_messages_for_intent(
        query=query, context=context,
        intent=intent_result.intent, history=history,
    ) if has_context else []

    return messages, context, has_context, intent_result


def _sse(data: str) -> str:
    """Format text as an SSE event."""
    lines = data.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "".join(f"data: {line}\n" for line in lines) + "\n"


# ===========================================================================
# POST /chat  — JSON response
# ===========================================================================

@router.post("", response_model=ChatbotResponse, summary="RAG Chatbot with Memory")
async def chatbot(request: ChatbotRequest) -> ChatbotResponse:
    session_id, history = _resolve_session(request)
    messages, context, has_context, ir = _build_pipeline(
        query=request.query,
        top_k=request.top_k,
        score_threshold=request.score_threshold,
        history=history,
    )

    # ── No context: return fallback immediately ───────────────────────────
    if not has_context:
        if not request.history:
            add_turn(session_id, request.query, FALLBACK_MESSAGE)
        logger.info("no_context_fallback", extra={
            "query": request.query[:100], "session_id": session_id
        })
        return ChatbotResponse(
            answer=FALLBACK_MESSAGE,
            context_used=context,
            query=request.query,
            session_id=session_id,
            turn_count=get_turn_count(session_id),
            intent=ir.intent.value,
            intent_label=ir.label,          # <-- correct attribute name
        )

    # ── LLM call — never raises, returns FALLBACK_RESPONSE on failure ─────
    llm = get_llm_client()
    t0 = time.monotonic()
    raw_answer = await llm.complete(messages)
    elapsed_ms = round((time.monotonic() - t0) * 1000)

    answer = extract_answer_for_intent(raw_answer, ir)

    logger.info("chat_response", extra={
        "session_id": session_id,
        "intent": ir.intent.value,
        "elapsed_ms": elapsed_ms,
        "answer_chars": len(answer),
        "is_fallback": answer == FALLBACK_RESPONSE,
    })

    if ir.intent == Intent.QA_ANSWER and not request.history:
        add_turn(session_id, request.query, answer)

    return ChatbotResponse(
        answer=answer,
        context_used=context,
        query=request.query,
        session_id=session_id,
        turn_count=get_turn_count(session_id),
        intent=ir.intent.value,
        intent_label=ir.label,              # <-- correct attribute name
    )


# ===========================================================================
# POST /chat/stream  — SSE streaming
# ===========================================================================

@router.post(
    "/stream",
    summary="RAG Chatbot Streaming with Memory",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def chatbot_stream(request: ChatbotRequest) -> StreamingResponse:
    session_id, history = _resolve_session(request)
    messages, context, has_context, ir = _build_pipeline(
        query=request.query,
        top_k=request.top_k,
        score_threshold=request.score_threshold,
        history=history,
    )

    async def event_stream():
        # ── No context ────────────────────────────────────────────────
        if not has_context:
            if not request.history:
                add_turn(session_id, request.query, FALLBACK_MESSAGE)
            yield _sse(FALLBACK_MESSAGE)
            yield _sse("[DONE]")
            return

        # ── Stream tokens ─────────────────────────────────────────────
        llm = get_llm_client()
        full_answer = ""
        output_started = False
        buffer = ""
        is_structured = ir.intent != Intent.QA_ANSWER
        marker = "────────────" if is_structured else "Answer:"

        try:
            async for token in llm.stream(messages):
                if not token:
                    continue
                if not output_started:
                    buffer += token
                    idx = buffer.find(marker)
                    if idx != -1:
                        after = buffer[idx:] if is_structured else buffer[idx + len(marker):]
                        if after.strip():
                            yield _sse(after)
                            full_answer += after
                            output_started = True
                    elif len(buffer) > 600:
                        yield _sse(buffer)
                        full_answer += buffer
                        output_started = True
                        buffer = ""
                else:
                    yield _sse(token)
                    full_answer += token

            if not output_started and buffer.strip():
                yield _sse(buffer.strip())
                full_answer = buffer.strip()

        except Exception as exc:
            logger.error("stream_error", extra={"error": str(exc)[:200]})
            yield _sse(FALLBACK_RESPONSE)
        else:
            if full_answer.strip() and not request.history:
                if ir.intent == Intent.QA_ANSWER:
                    add_turn(session_id, request.query, full_answer.strip())
        finally:
            yield _sse("[DONE]")

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":     "no-cache",
            "X-Accel-Buffering": "no",
            "Connection":        "keep-alive",
            "X-Session-Id":      session_id,
            "X-Turn-Count":      str(get_turn_count(session_id)),
            "X-Intent":          ir.intent.value,
            "X-Intent-Label":    ir.label,      # <-- correct attribute name
        },
    )


# ===========================================================================
# DELETE /chat/memory/{session_id}
# ===========================================================================

@router.delete("/memory/{session_id}", summary="Clear session memory")
async def clear_memory(session_id: str) -> dict:
    clear_session(session_id)
    return {"message": f"Session '{session_id}' cleared.", "session_id": session_id}


# ===========================================================================
# POST /chat/  — advanced endpoint
# ===========================================================================

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    use_rag: bool = Field(default=True)
    hybrid: bool | None = Field(default=None)
    rerank: bool | None = Field(default=None)


class SourceReference(BaseModel):
    source: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceReference]
    question: str


@router.post("/", response_model=ChatResponse, summary="Advanced RAG Q&A")
async def chat(request: ChatRequest) -> ChatResponse:
    llm = get_llm_client()
    sources: list[SourceReference] = []

    if request.use_rag:
        chunks = retrieve(
            query=request.question,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            normalize=settings.retrieval_normalize_query,
            hybrid=request.hybrid if request.hybrid is not None else settings.retrieval_hybrid,
            rerank=request.rerank if request.rerank is not None else settings.retrieval_rerank,
        )
        context = format_context(chunks)
        messages = build_rag_messages(question=request.question, context=context)
        sources = [SourceReference(source=c.source, score=c.score) for c in chunks]
    else:
        messages = build_chat_messages(question=request.question)

    answer = await llm.complete(messages)
    return ChatResponse(answer=answer, sources=sources, question=request.question)
