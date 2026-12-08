"""API authentication dependencies."""

import hmac

from fastapi import Header, HTTPException, status

from rovika.core.config import get_settings


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
) -> None:
    """Validate the API key supplied through the x-api-key header."""

    configured_key = get_settings().api_key.get_secret_value()

    if not configured_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API authentication is not configured.",
        )

    if not x_api_key or not hmac.compare_digest(
        x_api_key,
        configured_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )


def require_reviewer_api_key(
    x_reviewer_api_key: str | None = Header(
        default=None,
        alias="x-reviewer-api-key",
    ),
) -> None:
    """Validate the reviewer service key."""

    configured_key = (
        get_settings().reviewer_api_key.get_secret_value()
    )

    if not configured_key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Reviewer authentication is not configured.",
        )

    if not x_reviewer_api_key or not hmac.compare_digest(
        x_reviewer_api_key,
        configured_key,
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing reviewer API key.",
        )