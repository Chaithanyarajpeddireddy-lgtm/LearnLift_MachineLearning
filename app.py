"""Thin WSGI entry point exposing ``app`` for Gunicorn and local dev runs."""

import os

from learnlift import get_available_modules
from learnlift.web import create_app
from learnlift.web.services import (
    ARTIFACT_PIPELINES,
    DATA_CACHE,
    get_cached_dataset,
)
from learnlift.web.services import (
    load_startup_artifacts as _load_startup_artifacts,
)

__all__ = [
    "app",
    "create_app",
    "DATA_CACHE",
    "ARTIFACT_PIPELINES",
    "get_cached_dataset",
    "get_available_modules",
    "_load_startup_artifacts",
]

app = create_app()

if __name__ == "__main__":
    print("Pre-warming OULAD dataset cache...")
    try:
        get_cached_dataset("ALL")
    except Exception as err:
        print(f"Notice: {err}")
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=debug_mode)
