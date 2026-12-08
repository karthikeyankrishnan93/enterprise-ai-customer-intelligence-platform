"""FastAPI application entry point with global API rate limiting."""

import threading
import time

from collections import defaultdict, deque
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from math import ceil

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse, Response

from rovika.core.config import get_settings
from rovika.database.database import close_database
from rovika.api.routes import (
    health,
    predictions,
    documents,
    search,
    chat,
    agent,
)


settings = get_settings()


class GlobalRateLimitMiddleware(BaseHTTPMiddleware):
    """Enforce a per-client-IP sliding-window rate limit."""

    def __init__(
        self,
        app,
        max_requests: int = 60,
        window_seconds: int = 60,
    ):
        super().__init__(app)
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.requests = defaultdict(deque)
        self.lock = threading.Lock()

    async def dispatch(self, request: Request, call_next):
        # Do not count CORS preflight requests.
        if request.method == "OPTIONS":
            return await call_next(request)

        path = request.url.path

        # Apply limits to application API endpoints.
        api_prefixes = (
            "/health",
            "/predict",
            "/analyze",
            "/search",
            "/chat",
            "/agent",
        )

        if not path.startswith(api_prefixes):
            return await call_next(request)

        client_ip = (
            request.client.host
            if request.client is not None
            else "unknown"
        )

        now = time.monotonic()
        window_start = now - self.window_seconds

        with self.lock:
            timestamps = self.requests[client_ip]

            while timestamps and timestamps[0] <= window_start:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                retry_after = max(
                    1,
                    ceil(
                        self.window_seconds
                        - (now - timestamps[0])
                    ),
                )

                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Rate limit exceeded",
                        "detail": (
                            f"Maximum {self.max_requests} "
                            f"requests per {self.window_seconds} seconds"
                        ),
                    },
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(self.max_requests),
                        "X-RateLimit-Remaining": "0",
                    },
                )

            timestamps.append(now)
            remaining = self.max_requests - len(timestamps)

        response = await call_next(request)

        response.headers["X-RateLimit-Limit"] = str(
            self.max_requests
        )
        response.headers["X-RateLimit-Remaining"] = str(
            remaining
        )

        return response


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manage application startup and shutdown resources."""

    try:
        yield
    finally:
        await close_database()


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Enterprise AI Customer Intelligence and Operations Platform",
    debug=settings.debug,
    lifespan=lifespan,
)

# Global API rate limiting: 60 requests per minute per client IP.
app.add_middleware(
    GlobalRateLimitMiddleware,
    max_requests=60,
    window_seconds=60,
)

# CORS configuration.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=[
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS",
    ],
    allow_headers=[
        "Content-Type",
        "Authorization",
        "x-api-key",
        "x-reviewer-api-key",
    ],
)

# Register API routers.
app.include_router(health.router)
app.include_router(predictions.router)
app.include_router(documents.router)
app.include_router(search.router)
app.include_router(chat.router)
app.include_router(agent.router)