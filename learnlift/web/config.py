"""Environment-driven application configuration for LearnLift."""

import os
import tomllib
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[2]


def get_app_version() -> str:
    """Read package version from pyproject.toml as single source of truth."""
    pyproject = APP_ROOT / "pyproject.toml"
    if pyproject.exists():
        try:
            with pyproject.open("rb") as fh:
                data = tomllib.load(fh)
            version = data.get("project", {}).get("version")
            if isinstance(version, str) and version.strip():
                return version.strip()
        except Exception:
            pass
    return "1.0.0"


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, minimum: float = 0.1) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


class Config:
    """Runtime Flask configuration derived from environment variables."""

    APP_VERSION = get_app_version()
    BASE_DIR = str(APP_ROOT)
    SECRET_KEY = os.getenv("SECRET_KEY", "learnlift-stateless-web-session")

    LL_DEV = _env_bool("LL_DEV", False) or _env_bool("FLASK_DEBUG", False)
    TEMPLATES_AUTO_RELOAD = LL_DEV
    SEND_FILE_MAX_AGE_DEFAULT = 0 if LL_DEV else 31536000

    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    MAX_CONTENT_LENGTH = _env_int("MAX_CONTENT_LENGTH", 2 * 1024 * 1024, minimum=1024)
    LL_BATCH_ROW_CAP = _env_int("LL_BATCH_ROW_CAP", 2000, minimum=1)
    LL_MAX_TRAINING = _env_int("LL_MAX_TRAINING", 2, minimum=1)
    LL_TRAINING_TIMEOUT = _env_float("LL_TRAINING_TIMEOUT", 60.0, minimum=1.0)

    RATELIMIT_ENABLED = _env_bool("RATELIMIT_ENABLED", True)
    RATELIMIT_STORAGE_URI = os.getenv("RATELIMIT_STORAGE_URI", "memory://")
    LL_RATE_LIMIT_DEFAULT = os.getenv("LL_RATE_LIMIT_DEFAULT", "120 per minute")
    LL_RATE_LIMIT_TRAIN = os.getenv("LL_RATE_LIMIT_TRAIN", "20 per minute")
    RATELIMIT_HEADERS_ENABLED = True

    LL_CSP_MODE = os.getenv("LL_CSP_MODE", "enforce").strip().lower()
