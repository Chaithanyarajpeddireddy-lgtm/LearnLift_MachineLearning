"""Comprehensive endpoint contract tests covering all 24 supervised models, 6 unsupervised, tuning, batch, simulation, and error shapes."""

import pytest

import app as flask_app
from learnlift import CLASSIFICATION_REGISTRY, REGRESSION_REGISTRY
from learnlift.data import load_and_merge_oulad


@pytest.fixture()
def api_client(mini_oulad_dir, monkeypatch):
    flask_app.DATA_CACHE.clear()
    flask_app.ARTIFACT_PIPELINES["clf"] = None
    flask_app.ARTIFACT_PIPELINES["reg"] = None
    monkeypatch.setattr(flask_app, "get_cached_dataset", lambda module_id="ALL": load_and_merge_oulad(module_id, data_dir=mini_oulad_dir))
    monkeypatch.setattr(flask_app, "get_available_modules", lambda: [{"id": "ALL", "name": "All"}, {"id": "AAA", "name": "AAA"}])
    monkeypatch.setattr(flask_app, "_load_startup_artifacts", lambda: None)
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as c:
        yield c


def test_all_12_classifiers_and_12_regressors_succeed(api_client):
    assert len(CLASSIFICATION_REGISTRY) == 12
    assert len(REGRESSION_REGISTRY) == 12

    for key in CLASSIFICATION_REGISTRY:
        resp = api_client.post("/api/run-supervised", json={"type": "classification", "model": key, "test_size": 0.2})
        assert resp.status_code == 200, f"Classifier {key} failed: {resp.get_data(as_text=True)}"
        body = resp.get_json()
        assert body["status"] == "success"
        assert body["result"]["key"] == key

    for key in REGRESSION_REGISTRY:
        resp = api_client.post("/api/run-supervised", json={"type": "regression", "model": key, "test_size": 0.2})
        assert resp.status_code == 200, f"Regressor {key} failed: {resp.get_data(as_text=True)}"
        body = resp.get_json()
        assert body["status"] == "success"
        assert body["result"]["key"] == key


def test_all_6_unsupervised_and_other_apis_succeed(api_client):
    for algo in ["kmeans", "hierarchical", "dbscan", "pca", "tsne", "umap"]:
        payload = {"algorithm": algo}
        if algo == "tsne":
            payload["perplexity"] = 3
            payload["n_iter"] = 250
        elif algo == "umap":
            payload["n_neighbors"] = 3
        resp = api_client.post("/api/run-unsupervised", json=payload)
        assert resp.status_code == 200, f"Unsupervised {algo} failed: {resp.get_data(as_text=True)}"
        assert resp.get_json()["status"] == "success"

    for alg in ["dt", "rf", "gb", "knn", "lr"]:
        r_tune = api_client.post("/api/tune", json={"algorithm": alg})
        assert r_tune.status_code == 200
        assert r_tune.get_json()["status"] == "success"

    r_sweep = api_client.post("/api/tune-sweep", json={"algorithm": "dt"})
    assert r_sweep.status_code == 200
    assert r_sweep.get_json()["status"] == "success"

    r_live = api_client.post("/api/analytics-live", json={"module": "ALL", "early_warning": False})
    assert r_live.status_code == 200
    live = r_live.get_json()
    assert live["status"] == "success"
    assert len(live["cls_summary"]) == 12
    assert len(live["reg_summary"]) == 12

    r_eda = api_client.get("/api/eda-charts?module=ALL")
    assert r_eda.status_code == 200
    assert r_eda.get_json()["status"] == "success"

    r_csv = api_client.get("/api/export-preprocessed?module=ALL")
    assert r_csv.status_code == 200
    assert "text/csv" in r_csv.content_type

    for page in ["/visualization", "/models", "/analytics", "/about", "/favicon.ico"]:
        assert api_client.get(page).status_code == 200


def test_invalid_inputs_return_clean_error_shape(api_client):
    bad_calls = [
        ("/api/run-supervised", {"type": "classification", "test_size": 0.99}),
        ("/api/run-supervised", {"type": "classification", "test_size": "nan"}),
        ("/api/tune", {"algorithm": "unknown_alg"}),
        ("/api/tune-sweep", {"algorithm": "unknown_alg"}),
        ("/api/simulate", {"base_credits": "bad"}),
        ("/api/simulate", {"base_credits": float("nan") if False else "NaN"}),
        ("/api/simulate-curve", {"lever": "unknown_lever", "code_module": "AAA", "base_credits": 60, "base_submitted": 4, "base_lead_time": 30}),
        ("/api/batch-predict", {"students": "not-a-list"}),
        ("/api/batch-predict", {"students": [{"studied_credits": -5}]}),
        ("/api/analytics-live", "not-json"),
    ]
    for path, body in bad_calls:
        if isinstance(body, str):
            resp = api_client.post(path, data=body, content_type="application/json")
        else:
            resp = api_client.post(path, json=body)
        assert resp.status_code == 400, f"Expected 400 on {path} with {body}, got {resp.status_code}"
        data = resp.get_json()
        assert data["status"] == "error"
        assert isinstance(data["message"], str) and data["message"]

    r404_page = api_client.get("/does-not-exist")
    assert r404_page.status_code == 404
    assert "Page not found" in r404_page.get_data(as_text=True)

    r404_api = api_client.get("/api/does-not-exist")
    assert r404_api.status_code == 404
    assert r404_api.get_json()["status"] == "error"
