"""
Health check route.
"""
from fastapi import APIRouter
from app.config import settings

router = APIRouter(tags=["Health"])


@router.get("/health", summary="Health check")
async def health() -> dict:
    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "collection": settings.chroma_collection_name,
    }
