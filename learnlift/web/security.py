"""Security headers, CSP, structured request-ID logging, caching, and gzip hooks."""

import gzip
import logging
import time
import uuid

from flask import current_app, g, request

CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)

_COMPRESSIBLE_TYPES = {
    "text/html",
    "text/css",
    "application/javascript",
    "text/javascript",
    "application/json",
    "image/svg+xml",
}


class RequestIdFilter(logging.Filter):
    """Attach the active Flask request_id cleanly without ever logging request bodies."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            record.request_id = getattr(g, "request_id", "-")
        except RuntimeError:
            record.request_id = "-"
        return True


def configure_logging(app) -> None:
    """Configure structured logging using LOG_LEVEL without body leakage."""
    level_name = app.config.get("LOG_LEVEL", "INFO")
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler()
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(
        logging.Formatter("%(asctime)s level=%(levelname)s req=%(request_id)s logger=%(name)s msg=%(message)s")
    )
    app.logger.handlers.clear()
    app.logger.addHandler(handler)
    app.logger.setLevel(level)
    app.logger.propagate = False


def register_security_hooks(app) -> None:
    """Register request tracing, security headers, cache policy, and gzip hooks."""

    @app.before_request
    def _assign_request_context():
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:10]
        g.request_start = time.perf_counter()

    @app.after_request
    def _apply_headers_and_compression(response):
        # Structured request log (method, path, status, latency only — no body/student data)
        req_id = getattr(g, "request_id", "-")
        elapsed_ms = round((time.perf_counter() - getattr(g, "request_start", time.perf_counter())) * 1000, 1)
        response.headers.setdefault("X-Request-ID", req_id)
        if not current_app.config.get("TESTING"):
            current_app.logger.info(
                "%s %s status=%s duration_ms=%s", request.method, request.path, response.status_code, elapsed_ms
            )

        # Standard security headers
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        if request.is_secure:
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")

        csp_mode = current_app.config.get("LL_CSP_MODE", "report-only")
        if csp_mode == "enforce":
            response.headers.setdefault("Content-Security-Policy", CSP_POLICY)
        else:
            response.headers.setdefault("Content-Security-Policy-Report-Only", CSP_POLICY)

        # Caching policy: long-cache static in prod, no-cache HTML & dev static
        ctype = (response.content_type or "").split(";")[0].strip().lower()
        is_dev = bool(current_app.config.get("LL_DEV", False))
        if request.path.startswith("/Static/"):
            if is_dev:
                response.headers["Cache-Control"] = "no-cache"
            else:
                response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
        elif ctype == "text/html":
            response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            response.headers["Pragma"] = "no-cache"

        # Always advertise Vary: Accept-Encoding on compressible content types
        if ctype in _COMPRESSIBLE_TYPES:
            vary_existing = response.headers.get("Vary", "")
            if "Accept-Encoding" not in vary_existing:
                response.headers["Vary"] = f"{vary_existing}, Accept-Encoding".strip(", ")

        # Skip gzip in test client, streaming/304/204, already-encoded, or pre-compressed formats
        if (
            current_app.config.get("TESTING")
            or response.direct_passthrough
            or response.status_code in {204, 304}
            or response.headers.get("Content-Encoding")
            or ctype not in _COMPRESSIBLE_TYPES
        ):
            return response

        accept_enc = request.headers.get("Accept-Encoding", "")
        if "gzip" not in accept_enc.lower():
            return response

        body = response.get_data()
        if len(body) < 512:
            return response

        compressed = gzip.compress(body, compresslevel=5)
        response.set_data(compressed)
        response.headers["Content-Encoding"] = "gzip"
        response.headers["Content-Length"] = str(len(compressed))
        return response
