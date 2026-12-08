"""Protected document analysis API endpoint."""

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from rovika.api.dependencies import require_api_key
from rovika.document_analysis.analyzer import (
    DocumentAnalysisError,
    DocumentAnalyzer,
)
from rovika.document_analysis.schemas import (
    DocumentAnalysis,
    DocumentAnalysisRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    tags=["Document Analysis"],
    dependencies=[Depends(require_api_key)],
)


@router.post(
    "/analyze/document",
    response_model=DocumentAnalysis,
)
async def analyze_document(
    request: DocumentAnalysisRequest,
) -> DocumentAnalysis:
    """Analyze document text using the configured language model."""

    analyzer = None

    try:
        analyzer = DocumentAnalyzer()
        return await analyzer.analyze(request)

    except DocumentAnalysisError as exc:
        logger.warning("Document analysis failed: %s", str(exc))
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Document analysis could not be completed.",
        ) from exc

    except Exception as exc:
        logger.exception("Unexpected document analysis API error.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected document analysis error occurred.",
        ) from exc

    finally:
        if analyzer is not None:
            await analyzer.close()
