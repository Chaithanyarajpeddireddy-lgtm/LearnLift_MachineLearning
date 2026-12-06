"""Shared caching, artifact loading, validation helpers, and monkeypatch-safe resolvers."""

import hashlib
import json
import math
import os
import sys

import joblib

from learnlift import (
    get_available_modules as _pkg_get_available_modules,
)
from learnlift import (
    load_and_merge_oulad,
    run_single_classification_model,
    run_single_regression_model,
)
from learnlift.web.config import APP_ROOT

BASE_DIR = str(APP_ROOT)
DATA_CACHE: dict = {}
ARTIFACT_PIPELINES: dict = {"clf": None, "reg": None}
METRICS_CACHE: dict = {"mtime": None, "data": {}}


def compute_asset_version() -> str:
    """Compute short cache-busting hash from Static CSS, JS, and img asset mtimes."""
    hasher = hashlib.md5(usedforsecurity=False)
    static_root = os.path.join(BASE_DIR, "Static")
    for sub in ("css", "js", "img"):
        target = os.path.join(static_root, sub)
        if os.path.isfile(target):
            hasher.update(str(int(os.path.getmtime(target))).encode())
        elif os.path.isdir(target):
            for fname in sorted(os.listdir(target)):
                fpath = os.path.join(target, fname)
                if os.path.isfile(fpath):
                    hasher.update(str(int(os.path.getmtime(fpath))).encode())
    return hasher.hexdigest()[:8]


def load_benchmark_metrics() -> dict:
    """Read artifacts/metrics.json cleanly, refreshing when file mtime changes."""
    metrics_path = os.path.join(BASE_DIR, "artifacts", "metrics.json")
    if not os.path.exists(metrics_path):
        return {}
    try:
        mtime = os.path.getmtime(metrics_path)
        if METRICS_CACHE["mtime"] != mtime:
            with open(metrics_path, encoding="utf-8") as fh:
                METRICS_CACHE["data"] = json.load(fh)
            METRICS_CACHE["mtime"] = mtime
        return METRICS_CACHE["data"]
    except Exception:
        return {}


def load_startup_artifacts() -> None:
    """Load pre-trained joblib pipelines from artifacts/ if present."""
    clf_path = os.path.join(BASE_DIR, "artifacts", "clf.joblib")
    reg_path = os.path.join(BASE_DIR, "artifacts", "reg.joblib")
    if os.path.exists(clf_path) and ARTIFACT_PIPELINES["clf"] is None:
        ARTIFACT_PIPELINES["clf"] = joblib.load(clf_path)
    if os.path.exists(reg_path) and ARTIFACT_PIPELINES["reg"] is None:
        ARTIFACT_PIPELINES["reg"] = joblib.load(reg_path)


def resolve_startup_artifacts() -> None:
    """Honor app-level monkeypatches during tests while delegating to load_startup_artifacts."""
    app_mod = sys.modules.get("app")
    if app_mod is not None:
        override = getattr(app_mod, "_load_startup_artifacts", None)
        if override is not None and override is not load_startup_artifacts:
            override()
            return
    load_startup_artifacts()


def get_cached_dataset(module_id: str = "ALL"):
    """Retrieve preprocessed DataFrame from memory cache or load it cleanly."""
    if module_id not in DATA_CACHE:
        try:
            DATA_CACHE[module_id] = load_and_merge_oulad(module_id)
        except Exception:
            DATA_CACHE[module_id] = load_and_merge_oulad("ALL")
    return DATA_CACHE[module_id]


def resolve_dataset(module_id: str = "ALL"):
    """Honor app-level get_cached_dataset monkeypatches in tests cleanly."""
    app_mod = sys.modules.get("app")
    if app_mod is not None:
        override = getattr(app_mod, "get_cached_dataset", None)
        if override is not None and override is not get_cached_dataset:
            return override(module_id)
    return get_cached_dataset(module_id)


def resolve_modules():
    """Honor app-level get_available_modules monkeypatches in tests cleanly."""
    app_mod = sys.modules.get("app")
    if app_mod is not None:
        override = getattr(app_mod, "get_available_modules", None)
        if override is not None and override is not _pkg_get_available_modules:
            return override()
    return _pkg_get_available_modules()


def get_inference_pipelines(module_id: str = "ALL"):
    """Return persisted startup pipelines for ALL-module inference or train/cache fallback."""
    resolve_startup_artifacts()
    if module_id == "ALL" and ARTIFACT_PIPELINES["clf"] is not None and ARTIFACT_PIPELINES["reg"] is not None:
        return ARTIFACT_PIPELINES["clf"], ARTIFACT_PIPELINES["reg"]

    df = resolve_dataset(module_id)
    clf_res = run_single_classification_model(df, "lightgbm")
    reg_res = run_single_regression_model(df, "xgb_reg")
    if module_id == "ALL":
        ARTIFACT_PIPELINES["clf"] = clf_res["pipeline"]
        ARTIFACT_PIPELINES["reg"] = reg_res["pipeline"]
    return clf_res["pipeline"], reg_res["pipeline"]


def parse_bool(val, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def parse_float(data: dict, key: str, default: float, min_val: float | None = None, max_val: float | None = None) -> float:
    raw = data.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"Invalid numeric value for '{key}': {raw!r}")
    try:
        num = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for '{key}': {raw!r}") from exc
    if not math.isfinite(num):
        raise ValueError(f"Non-finite numeric value for '{key}': {raw!r}")
    if min_val is not None and num < min_val:
        raise ValueError(f"Field '{key}' must be >= {min_val}, got {num}")
    if max_val is not None and num > max_val:
        raise ValueError(f"Field '{key}' must be <= {max_val}, got {num}")
    return num


def parse_int(data: dict, key: str, default: int, min_val: int | None = None, max_val: int | None = None) -> int:
    raw = data.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"Invalid integer value for '{key}': {raw!r}")
    try:
        num = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer value for '{key}': {raw!r}") from exc
    if min_val is not None and num < min_val:
        raise ValueError(f"Field '{key}' must be >= {min_val}, got {num}")
    if max_val is not None and num > max_val:
        raise ValueError(f"Field '{key}' must be <= {max_val}, got {num}")
    return num


def parse_student_payload(data: dict, prefix: str = "") -> dict:
    """Validate and extract student profile dictionary from JSON request."""
    credits_key = f"{prefix}credits" if prefix else "studied_credits"
    attempts_key = f"{prefix}attempts" if prefix else "num_of_prev_attempts"
    submitted_key = f"{prefix}submitted" if prefix else "assessments_submitted"
    lead_key = f"{prefix}lead_time" if prefix else "registration_lead_time"

    return {
        "code_module": str(data.get("code_module", "BBB")),
        "gender": str(data.get("gender", "M")),
        "highest_education": str(data.get("highest_education", "A Level or Equivalent")),
        "imd_band": str(data.get("imd_band", "50-60%")),
        "age_band": str(data.get("age_band", "0-35")),
        "disability": str(data.get("disability", "N")),
        "studied_credits": parse_float(data, credits_key, 60, min_val=0, max_val=600),
        "num_of_prev_attempts": parse_float(data, attempts_key, 0, min_val=0, max_val=20),
        "assessments_submitted": parse_float(data, submitted_key, 4, min_val=0, max_val=50),
        "registration_lead_time": parse_float(data, lead_key, 30, min_val=0, max_val=500),
    }
