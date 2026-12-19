"""Contract, benchmark-consistency, and API tests for /how-it-works and /api/pipeline/student."""

import json
import pathlib
import re

import pytest

from learnlift import CLASSIFICATION_REGISTRY, REGRESSION_REGISTRY
from learnlift.data import load_and_merge_oulad
from learnlift.web import create_app
from learnlift.web import services as web_services

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture()
def hiw_client(mini_oulad_dir, monkeypatch):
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


def test_how_it_works_page_matches_metrics_and_registries(hiw_client):
    _app, client = hiw_client
    resp = client.get("/how-it-works")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)

    match = re.search(r'<script id="hiwPipelineJson" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert match is not None
    payload = json.loads(match.group(1))

    assert len(payload["stages"]) == 10
    assert payload["stages"][-1]["status"] == "planned"
    assert payload["stages"][-1]["status_label"] == "Not built yet"

    metrics = json.loads((ROOT_DIR / "artifacts" / "metrics.json").read_text(encoding="utf-8"))
    cv = metrics["group_cv_5fold"]
    cls_count = len(CLASSIFICATION_REGISTRY)
    reg_count = len(REGRESSION_REGISTRY)
    total_models = cls_count + reg_count + 6

    assert payload["total_models"] == total_models
    assert payload["dataset_rows"] == metrics["dataset_rows"]

    serialized = json.dumps(payload)
    assert f"{metrics['dataset_rows']:,}" in serialized
    assert f"{metrics['regression_rows']:,}" in serialized
    assert str(cv["clf_no_vle_cv5"]["cv_acc_mean"]) in serialized
    assert str(cv["clf_with_vle_cv5"]["cv_acc_mean"]) in serialized
    assert str(cv["clf_day60_cv5"]["cv_auc_mean"]) in serialized
    assert str(cv["reg_day60_cv5"]["cv_r2_mean"]) in serialized

    vle_kb = f"{(ROOT_DIR / 'Datasets' / 'vle_summary.csv.gz').stat().st_size / 1024:.1f} KB"
    assert payload["vle_size"] == vle_kb


def test_pipeline_student_endpoint_success_and_validation(hiw_client):
    _app, client = hiw_client

    r0 = client.get("/api/pipeline/student?seed=0")
    assert r0.status_code == 200
    b0 = r0.get_json()
    assert b0["status"] == "success"
    assert b0["sample_label"] == "Sample student #0"
    assert "id_student" not in json.dumps(b0)
    assert b0["split"]["split_role"] in {"Training fold (80%)", "Held-out test fold (20%)"}
    assert len(b0["prediction"]["explanations"]) <= 3

    for bad_seed in ("abc", "-1", "1.5"):
        bad = client.get(f"/api/pipeline/student?seed={bad_seed}")
        assert bad.status_code == 400
        assert bad.get_json()["status"] == "error"


def test_pipeline_student_rate_limit(mini_oulad_dir, monkeypatch):
    web_services.DATA_CACHE.clear()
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
        "LL_RATE_LIMIT_DEFAULT": "2 per minute",
    })
    with app_rl.test_client() as client:
        assert client.get("/api/pipeline/student?seed=0").status_code == 200
        assert client.get("/api/pipeline/student?seed=1").status_code == 200
        r429 = client.get("/api/pipeline/student?seed=2")
        assert r429.status_code == 429
        assert r429.get_json()["status"] == "error"
