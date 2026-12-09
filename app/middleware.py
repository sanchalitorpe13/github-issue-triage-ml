"""
Production Security, Rate Limiting, and Latency Observability Middleware.
Provides sliding-window API rate limiting, defensive security headers,
and request execution timing without external dependencies.
"""
from collections import defaultdict, deque
from datetime import datetime, timezone
import threading
import time
from typing import Deque, Dict, Set
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config.settings import settings
from src.triage_ml.utils.logger import get_logger

logger = get_logger("middleware")

# Health & documentation paths exempt from rate limiting
EXEMPT_PATHS: Set[str] = {
    "/health",
    "/health/live",
    "/health/ready",
    "/api/v1/health",
    "/docs",
    "/redoc",
    "/openapi.json",
}


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Adds standard HTTP security headers and request latency telemetry."""

    async def dispatch(self, request: Request, call_next):
        start_time = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Thread-safe in-memory sliding-window rate limiter per client IP.
    Protects ML inference and GitHub API proxy endpoints from abuse.
    """

    def __init__(
        self,
        app,
        max_requests: int = 120,
        window_seconds: int = 60,
        enabled: bool = True,
    ):
        super().__init__(app)
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self.enabled = enabled
        self._requests: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _get_client_ip(self, request: Request) -> str:
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()
        if request.client and request.client.host:
            return request.client.host
        return "unknown"

    def reset(self) -> None:
        """Clears stored rate-limit buckets (useful for tests)."""
        with self._lock:
            self._requests.clear()

    async def dispatch(self, request: Request, call_next):
        if not self.enabled or request.url.path in EXEMPT_PATHS or request.method == "OPTIONS":
            return await call_next(request)

        client_ip = self._get_client_ip(request)
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._requests[client_ip]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])))
                logger.warning(f"Rate limit exceeded for client IP '{client_ip}' on {request.url.path}")
                return JSONResponse(
                    status_code=429,
                    headers={
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(self.max_requests),
                        "X-RateLimit-Remaining": "0",
                    },
                    content={
                        "error": "RateLimitExceeded",
                        "message": f"Too many requests. Limit is {self.max_requests} requests per {self.window_seconds}s.",
                        "status_code": 429,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "path": request.url.path,
                    },
                )

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response
