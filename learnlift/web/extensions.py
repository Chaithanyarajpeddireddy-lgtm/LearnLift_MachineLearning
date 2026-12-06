"""Rate limiting and bounded training concurrency extensions."""

import concurrent.futures
import threading
from functools import wraps

from flask import current_app, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

limiter = Limiter(key_func=get_remote_address, headers_enabled=True)


class TrainingBusyError(RuntimeError):
    """Raised when all concurrent training slots are busy."""


class TrainingTimeoutError(TimeoutError):
    """Raised when a training job exceeds the configured timeout."""


def init_extensions(app) -> None:
    """Bind rate limiter and bounded training concurrency semaphore to app."""
    limiter.default_limits = [app.config["LL_RATE_LIMIT_DEFAULT"]]
    limiter.init_app(app)

    @limiter.request_filter
    def _bypass_limits_when_disabled() -> bool:
        if current_app.config.get("FORCE_RATELIMIT_IN_TESTS"):
            return False
        if not current_app.config.get("RATELIMIT_ENABLED", True):
            return True
        return bool(current_app.config.get("TESTING"))
    max_workers = max(1, int(app.config.get("LL_MAX_TRAINING", 2)))
    app.extensions["training_semaphore"] = threading.BoundedSemaphore(max_workers)
    app.extensions["training_executor"] = concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers, thread_name_prefix="ll-train"
    )


def run_with_training_guard(fn, *args, **kwargs):
    """Execute fn under bounded training semaphore and wall-clock timeout."""
    sem: threading.BoundedSemaphore = current_app.extensions["training_semaphore"]
    executor: concurrent.futures.ThreadPoolExecutor = current_app.extensions["training_executor"]
    timeout = float(current_app.config.get("LL_TRAINING_TIMEOUT", 60.0))

    if not sem.acquire(blocking=False):
        raise TrainingBusyError("Training workers are busy. Please retry shortly.")
    try:
        if current_app.config.get("TESTING"):
            return fn(*args, **kwargs)
        future = executor.submit(fn, *args, **kwargs)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError as exc:
            raise TrainingTimeoutError("Training request timed out.") from exc
    finally:
        sem.release()


def training_limit_decorator():
    """Apply strict training rate limit using configured limit string."""
    def _limit():
        return current_app.config.get("LL_RATE_LIMIT_TRAIN", "20 per minute")

    return limiter.limit(_limit)


def guarded_training_endpoint(fn):
    """Wrap route handler with strict training semaphore & clean 503 responses."""
    @wraps(fn)
    def _wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except TrainingBusyError as exc:
            resp = jsonify({"status": "error", "message": str(exc)})
            resp.status_code = 503
            resp.headers["Retry-After"] = "5"
            return resp
        except TrainingTimeoutError as exc:
            resp = jsonify({"status": "error", "message": str(exc)})
            resp.status_code = 503
            resp.headers["Retry-After"] = "5"
            return resp

    return _wrapped
