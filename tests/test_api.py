"""Flask endpoint smoke tests and input validation checks using synthetic mini-OULAD data."""

import pytest

import app as flask_app
from learnlift.data import load_and_merge_oulad


@pytest.fixture()
def client(mini_oulad_dir, monkeypatch):
    flask_app.DATA_CACHE.clear()
    flask_app.ARTIFACT_PIPELINES["clf"] = None
    flask_app.ARTIFACT_PIPELINES["reg"] = None

    def _mock_cached_dataset(module_id="ALL"):
        return load_and_merge_oulad(module_id, data_dir=mini_oulad_dir)

    monkeypatch.setattr(flask_app, "get_cached_dataset", _mock_cached_dataset)
    monkeypatch.setattr(flask_app, "get_available_modules", lambda: [{"id": "ALL", "name": "All"}, {"id": "AAA", "name": "AAA"}])
    monkeypatch.setattr(flask_app, "_load_startup_artifacts", lambda: None)

    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as test_client:
        yield test_client


def test_core_pages_return_200(client):
    for path in ["/", "/dataset", "/preprocessing", "/eda", "/supervised", "/unsupervised", "/playground", "/simulator", "/predict", "/batch", "/api/modules", "/health"]:
        resp = client.get(path)
        assert resp.status_code == 200, f"GET {path} returned {resp.status_code}"
    health = client.get("/health").get_json()
    assert health["status"] == "ok"


def test_api_run_supervised_classification_and_regression(client):
    resp_cls = client.post("/api/run-supervised", json={"type": "classification", "model": "id3", "early_warning": True})
    assert resp_cls.status_code == 200
    body = resp_cls.get_json()
    assert body["status"] == "success"
    assert body["result"]["key"] == "entropy_full"
    assert body["result"]["early_warning"] is True

    resp_reg = client.post("/api/run-supervised", json={"type": "regression", "model": "ridge", "test_size": 0.25})
    assert resp_reg.status_code == 200
    assert resp_reg.get_json()["status"] == "success"


def test_api_predict_and_simulate_and_batch(client):
    resp_pred = client.post("/api/predict", json={
        "code_module": "AAA",
        "studied_credits": 60,
        "num_of_prev_attempts": 0,
        "assessments_submitted": 2,
        "registration_lead_time": 30,
    })
    assert resp_pred.status_code == 200
    data = resp_pred.get_json()
    assert data["status"] == "success"
    assert 0 <= data["predicted_grade"] <= 100
    assert 0 <= data["pass_probability"] <= 100
    assert isinstance(data["explanations"], list)

    resp_sim = client.post("/api/simulate", json={
        "code_module": "AAA",
        "base_credits": 120,
        "base_submitted": 1,
        "sim_credits": 60,
        "sim_submitted": 2,
    })
    assert resp_sim.status_code == 200
    assert resp_sim.get_json()["status"] == "success"

    resp_batch = client.post("/api/batch-predict", json={"module": "ALL"})
    assert resp_batch.status_code == 200
    assert resp_batch.get_json()["status"] == "success"


def test_api_input_validation_returns_400_json(client):
    # Invalid JSON payload
    r1 = client.post("/api/predict", data="not-json", content_type="application/json")
    assert r1.status_code == 400
    assert r1.get_json()["status"] == "error"

    # Negative credits
    r2 = client.post("/api/predict", json={"studied_credits": -50})
    assert r2.status_code == 400
    assert r2.get_json()["status"] == "error"

    # Non-numeric assessments_submitted
    r3 = client.post("/api/predict", json={"assessments_submitted": "invalid"})
    assert r3.status_code == 400
    assert r3.get_json()["status"] == "error"

    # Invalid supervised paradigm
    r4 = client.post("/api/run-supervised", json={"type": "reinforcement"})
    assert r4.status_code == 400
    assert r4.get_json()["status"] == "error"

    # Unknown unsupervised algorithm
    r5 = client.post("/api/run-unsupervised", json={"algorithm": "spectral_unknown"})
    assert r5.status_code == 400
    assert r5.get_json()["status"] == "error"
