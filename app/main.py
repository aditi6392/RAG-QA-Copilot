"""
Application entry point — Valura QA Copilot.
"""
import logging
import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.routes import chat, ingest, generate, health

# ---------------------------------------------------------------------------
# Logging setup — structured, level controlled by DEBUG env var
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger("valura.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm up the vector store and LLM client on startup."""
    from app.retrieval.vector_store import get_vector_store
    from app.llm.client import get_llm_client

    logger.info("startup: connecting to ChromaDB...")
    get_vector_store()
    logger.info("startup: initialising LLM client (%s)...", settings.llm_provider)
    get_llm_client()
    logger.info("startup: Valura QA Copilot ready")
    yield
    logger.info("shutdown: Valura QA Copilot stopped")


app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description=(
        "QA Copilot — a RAG-powered chatbot for software quality assurance. "
        "Supports OpenAI and Google Gemini with ChromaDB as the vector store."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Global exception handler — never expose raw tracebacks to clients
# ---------------------------------------------------------------------------

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unhandled_exception",
        exc_info=exc,
        extra={"path": request.url.path, "method": request.method},
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again."},
    )

# ---------------------------------------------------------------------------
# Request logging middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.monotonic()
    logger.info(
        "request_start",
        extra={"method": request.method, "path": request.url.path},
    )
    try:
        response = await call_next(request)
    except Exception as exc:
        logger.error("request_error", exc_info=exc)
        raise
    elapsed_ms = round((time.monotonic() - start) * 1000)
    logger.info(
        "request_end",
        extra={
            "method":     request.method,
            "path":       request.url.path,
            "status":     response.status_code,
            "elapsed_ms": elapsed_ms,
        },
    )
    return response

# ---------------------------------------------------------------------------
# CORS — adjust origins for production
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(health.router)
app.include_router(chat.router)
app.include_router(ingest.router)
app.include_router(generate.router)
