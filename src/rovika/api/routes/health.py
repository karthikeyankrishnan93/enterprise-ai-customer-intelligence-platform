"""Health-check endpoint."""

from fastapi import APIRouter

from rovika.core.config import get_settings

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Return basic application health information."""

    settings = get_settings()

    return {
        "status": "ok",
        "service": settings.app_name,
    }
