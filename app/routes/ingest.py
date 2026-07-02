"""
Ingestion routes — upload documents or submit raw text for indexing.
"""
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.ingestion.ingest import ingest_file, ingest_text
from app.retrieval.vector_store import reset_vector_store

router = APIRouter(prefix="/ingest", tags=["Ingestion"])

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "text/markdown",
}


class IngestTextRequest(BaseModel):
    text: str
    source: str = "inline"
    chunk_size: int = 1000
    chunk_overlap: int = 150


class IngestResponse(BaseModel):
    message: str
    chunks_stored: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post("/file", response_model=IngestResponse, summary="Upload and index a document")
async def ingest_file_endpoint(
    file: UploadFile = File(...),
    chunk_size: int = Form(default=1000),
    chunk_overlap: int = Form(default=150),
) -> IngestResponse:
    """
    Accept a file upload (PDF, DOCX, TXT, MD) and ingest it into ChromaDB.
    """
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported file type '{file.content_type}'. "
                f"Allowed: {', '.join(ALLOWED_CONTENT_TYPES)}"
            ),
        )

    # Write to a temp file so loaders can access it by path
    suffix = Path(file.filename or "upload").suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        count = ingest_file(
            tmp_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    return IngestResponse(
        message=f"Successfully ingested '{file.filename}'.",
        chunks_stored=count,
    )


@router.post("/text", response_model=IngestResponse, summary="Ingest raw text")
async def ingest_text_endpoint(request: IngestTextRequest) -> IngestResponse:
    """
    Ingest a plain text string directly into ChromaDB.
    Useful for programmatic ingestion without a file upload.
    """
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="Text must not be empty.")

    try:
        count = ingest_text(
            request.text,
            source=request.source,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        message="Text ingested successfully.",
        chunks_stored=count,
    )


@router.delete("/reset", summary="Clear the vector store")
async def reset_store() -> dict:
    """
    Delete all documents from the ChromaDB collection.
    Use with caution — this cannot be undone.
    """
    try:
        reset_vector_store()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"message": "Vector store cleared successfully."}
