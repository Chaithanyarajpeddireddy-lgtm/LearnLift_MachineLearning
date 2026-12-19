"""Security headers, rate limiting, concurrency guard, batch hardening, and static-asset tests."""

import os
import pathlib
import re

import pandas as pd
import pytest

from learnlift.data import is_demo_mode, load_and_merge_oulad
from learnlift.web import create_app
from learnlift.web import services as web_services
from learnlift.web.config import get_app_version


@pytest.fixture()
def hardened_client(mini_oulad_dir, monkeypatch):
    web_services.DATA_CACHE.clear()
    web_services.ARTIFACT_PIPELINES["clf"] = None
    web_services.ARTIFACT_PIPELINES["reg"] = None

    monkeypatch.setattr(
        web_services,
        "get_cached_dataset",
        lambda module_id="ALL": load_and_merge_oulad(module_id, data_dir=mini_oulad_dir),
    )
    monkeypatch.setattr(web_services, "load_startup_artifacts", lambda: None)

    app = create_app({"TESTING": True, "RATELIMIT_ENABLED": False, "LL_CSP_MODE": "enforce"})
    with app.test_client() as client:
        yield app, client


def test_security_and_cache_headers_and_health(hardened_client):
    _app, client = hardened_client
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    csp = html_resp.headers.get("Content-Security-Policy", "")
    assert "script-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp
    assert "Strict-Transport-Security" not in html_resp.headers
    assert html_resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert html_resp.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert "camera=()" in html_resp.headers.get("Permissions-Policy", "")
    assert html_resp.headers.get("X-Request-ID")
    assert "no-cache" in html_resp.headers.get("Cache-Control", "")
    assert "Accept-Encoding" in html_resp.headers.get("Vary", "")

    https_resp = client.get("/health", base_url="https://localhost")
    assert https_resp.status_code == 200
    assert "max-age=31536000" in https_resp.headers.get("Strict-Transport-Security", "")

    static_resp = client.get("/Static/css/tokens.css")
    assert static_resp.status_code == 200
    assert "max-age=31536000" in static_resp.headers.get("Cache-Control", "")

    health = client.get("/health").get_json()
    assert health["status"] == "ok"
    assert health["version"] == get_app_version()
    assert health["version"] == "1.1.0"
    assert "demo_mode" in health
    assert "artifacts_loaded" in health


def test_gzip_compression_works_when_not_testing(mini_oulad_dir, monkeypatch):
    monkeypatch.setattr(
        web_services,
        "get_cached_dataset",
        lambda module_id="ALL": load_and_merge_oulad(module_id, data_dir=mini_oulad_dir),
    )
    monkeypatch.setattr(web_services, "load_startup_artifacts", lambda: None)
    app = create_app({"TESTING": False, "RATELIMIT_ENABLED": False})
    with app.test_client() as client:
        resp = client.get("/", headers={"Accept-Encoding": "gzip"})
        assert resp.status_code == 200
        assert resp.headers.get("Content-Encoding") == "gzip"
        assert "Accept-Encoding" in resp.headers.get("Vary", "")

        png_resp = client.get("/Static/img/social-preview.png", headers={"Accept-Encoding": "gzip"})
        assert png_resp.status_code == 200
        assert png_resp.headers.get("Content-Encoding") is None


def test_oversize_payload_returns_413_and_batch_row_cap_returns_400(mini_oulad_dir, monkeypatch):
    monkeypatch.setattr(
        web_services,
        "get_cached_dataset",
        lambda module_id="ALL": load_and_merge_oulad(module_id, data_dir=mini_oulad_dir),
    )
    monkeypatch.setattr(web_services, "load_startup_artifacts", lambda: None)
    app = create_app({"TESTING": True, "MAX_CONTENT_LENGTH": 256, "LL_BATCH_ROW_CAP": 3})
    with app.test_client() as client:
        big_body = {"students": [{"code_module": "AAA", "studied_credits": 60}] * 20}
        r413 = client.post("/api/batch-predict", json=big_body)
        assert r413.status_code == 413
        assert r413.get_json()["status"] == "error"

    app_cap = create_app({"TESTING": True, "LL_BATCH_ROW_CAP": 2})
    with app_cap.test_client() as client:
        row = {"code_module": "AAA", "studied_credits": 60}
        r_cap = client.post("/api/batch-predict", json={"students": [row, row, row]})
        assert r_cap.status_code == 400
        assert "row limit" in r_cap.get_json()["message"].lower()


def test_batch_xss_payload_is_handled_safely_and_nan_json_clean(mini_oulad_dir, monkeypatch):
    df = load_and_merge_oulad("ALL", data_dir=mini_oulad_dir).copy()
    df.loc[df.index[0], "assessments_submitted"] = float("nan")
    monkeypatch.setattr(web_services, "get_cached_dataset", lambda module_id="ALL": df)
    monkeypatch.setattr(web_services, "load_startup_artifacts", lambda: None)

    app = create_app({"TESTING": True})
    with app.test_client() as client:
        page_resp = client.get("/batch")
        assert page_resp.status_code == 200
        html = page_resp.get_data(as_text=True)
        # Ensure JSON island contains no bare NaN tokens
        assert ": NaN" not in html and ":NaN" not in html

        xss_resp = client.post(
            "/api/batch-predict",
            json={
                "students": [
                    {
                        "id_student": "<script>alert(1)</script>",
                        "code_module": "AAA",
                        "highest_education": "<img src=x onerror=alert(1)>",
                        "studied_credits": 60,
                        "assessments_submitted": 3,
                    }
                ]
            },
        )
        assert xss_resp.status_code == 200
        data = xss_resp.get_json()
        assert data["status"] == "success"
        assert data["results"][0]["student_id"] == "<script>alert(1)</script>"


def test_rate_limit_returns_429_and_training_guard_returns_503(mini_oulad_dir, monkeypatch):
    monkeypatch.setattr(
        web_services,
        "get_cached_dataset",
        lambda module_id="ALL": load_and_merge_oulad(module_id, data_dir=mini_oulad_dir),
    )
    monkeypatch.setattr(web_services, "load_startup_artifacts", lambda: None)

    app_rl = create_app({
        "TESTING": True,
        "FORCE_RATELIMIT_IN_TESTS": True,
        "RATELIMIT_ENABLED": True,
        "LL_RATE_LIMIT_TRAIN": "2 per minute",
    })
    with app_rl.test_client() as client:
        assert client.post("/api/run-supervised", json={"type": "classification", "model": "lr"}).status_code == 200
        assert client.post("/api/run-supervised", json={"type": "classification", "model": "lr"}).status_code == 200
        r429 = client.post("/api/run-supervised", json={"type": "classification", "model": "lr"})
        assert r429.status_code == 429
        assert r429.get_json()["status"] == "error"
        assert "Retry-After" in r429.headers

    app_sem = create_app({"TESTING": True, "LL_MAX_TRAINING": 1})
    sem = app_sem.extensions["training_semaphore"]
    assert sem.acquire(blocking=False) is True
    try:
        with app_sem.test_client() as client:
            r503 = client.post("/api/run-supervised", json={"type": "classification", "model": "lr"})
            assert r503.status_code == 503
            assert r503.get_json()["status"] == "error"
            assert "Retry-After" in r503.headers
    finally:
        sem.release()


def test_500_error_handler_masks_internal_details(mini_oulad_dir, monkeypatch):
    def _boom(_module_id="ALL"):
        raise RuntimeError("SECRET_INTERNAL_PATH_C:/secret")

    monkeypatch.setattr(web_services, "resolve_dataset", _boom)
    import learnlift.web.blueprints.api as api_mod
    import learnlift.web.blueprints.pages as pages_mod

    monkeypatch.setattr(api_mod, "resolve_dataset", _boom)
    monkeypatch.setattr(pages_mod, "resolve_dataset", _boom)
    app = create_app({"TESTING": True, "PROPAGATE_EXCEPTIONS": False})
    with app.test_client() as client:
        r_api = client.get("/api/eda-charts")
        assert r_api.status_code == 500
        body = r_api.get_json()
        assert body["status"] == "error"
        assert "SECRET_INTERNAL_PATH" not in body["message"]
        assert "ref:" in body["message"]

        r_html = client.get("/visualization")
        assert r_html.status_code == 500
        html = r_html.get_data(as_text=True)
        assert "SECRET_INTERNAL_PATH" not in html
        assert "Reference error ID" in html


def test_all_static_assets_referenced_in_templates_exist_with_exact_case():
    root = pathlib.Path(__file__).resolve().parent.parent
    templates_dir = root / "templates"
    static_dir = root / "Static"

    referenced = set()
    for tpl in templates_dir.glob("*.html"):
        text = tpl.read_text(encoding="utf-8")
        for match in re.findall(r"url_for\(\s*['\"]static['\"]\s*,\s*filename\s*=\s*['\"]([^'\"]+)['\"]", text):
            referenced.add(match)

    assert referenced, "Expected static assets referenced in templates"
    assert static_dir.name == "Static"
    for rel_path in sorted(referenced):
        target = static_dir / rel_path
        assert target.is_file(), f"Missing static asset: Static/{rel_path}"
        # Verify exact path casing on Windows
        cur = static_dir
        for part in pathlib.Path(rel_path).parts:
            entries = [p.name for p in cur.iterdir()]
            assert part in entries, f"Case mismatch for Static/{rel_path}: {part!r} not in {entries}"
            cur = cur / part


def test_env_demo_mode_flag(monkeypatch):
    monkeypatch.setenv("LL_DEMO_MODE", "1")
    assert is_demo_mode() is True
    assert isinstance(pd.DataFrame(), pd.DataFrame)
    assert os.getenv("LL_DEMO_MODE") == "1"


def test_templates_have_no_inline_scripts_or_event_handlers():
    root = pathlib.Path(__file__).resolve().parent.parent
    templates_dir = root / "templates"
    inline_handler_re = re.compile(r"\bon(?:click|change|submit|input|keydown|load)\s*=", re.IGNORECASE)

    for tpl in templates_dir.glob("*.html"):
        for lineno, line in enumerate(tpl.read_text(encoding="utf-8").splitlines(), 1):
            if "<script" in line and 'type="application/json"' not in line and "src=" not in line:
                raise AssertionError(f"Inline <script> found in {tpl.name}:{lineno}")
            assert not inline_handler_re.search(line), f"Inline JS event handler found in {tpl.name}:{lineno}"


def test_export_preprocessed_sanitizes_module_header(hardened_client):
    _app, client = hardened_client
    resp = client.get("/api/export-preprocessed?module=../../etc/passwd%0d%0aX-Inject:1")
    assert resp.status_code == 200
    disp = resp.headers.get("Content-Disposition", "")
    assert "\r" not in disp and "\n" not in disp
    assert ".." not in disp and "/" not in disp
    assert disp.startswith("attachment; filename=oulad_preprocessed_")
