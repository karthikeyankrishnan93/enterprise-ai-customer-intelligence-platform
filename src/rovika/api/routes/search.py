"""Protected semantic document search API."""

import logging
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field

from rovika.api.dependencies import require_api_key
from rovika.rag.retrieval_service import (
    RAGRetrievalError,
    RAGRetrievalService,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["RAG Search"],
    dependencies=[Depends(require_api_key)],
)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=5000)
    limit: int = Field(default=5, ge=1, le=20)
    source_file: str | None = Field(default=None, max_length=255)
    score_threshold: float | None = Field(default=None, ge=-1, le=1)


@lru_cache(maxsize=1)
def get_retrieval_service() -> RAGRetrievalService:
    """Create and cache one retrieval service instance."""
    return RAGRetrievalService()


@router.post("/search")
def search_documents(request: SearchRequest) -> dict[str, Any]:
    """Retrieve semantically relevant document chunks."""

    try:
        service = get_retrieval_service()

        result = service.search(
            query=request.query,
            limit=request.limit,
            source_file=request.source_file,
            score_threshold=request.score_threshold,
        )

        return result

    except RAGRetrievalError as exc:
        logger.warning("RAG search failed: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document search is temporarily unavailable.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected RAG search API error.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retrieval service is unavailable.",
        ) from exc
