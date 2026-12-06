"""Tests for Simulator v2 additive endpoints (/api/simulate-impact and /api/simulate-curve)."""

import pytest

import app as flask_app
from learnlift.data import load_and_merge_oulad


@pytest.fixture()
def sim_client(mini_oulad_dir, monkeypatch):
    flask_app.DATA_CACHE.clear()
    flask_app.ARTIFACT_PIPELINES["clf"] = None
    flask_app.ARTIFACT_PIPELINES["reg"] = None

    def _mock_cached_dataset(module_id="ALL"):
        return load_and_merge_oulad(module_id, data_dir=mini_oulad_dir)

    monkeypatch.setattr(flask_app, "get_cached_dataset", _mock_cached_dataset)
    monkeypatch.setattr(flask_app, "_load_startup_artifacts", lambda: None)

    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as client:
        yield client


def test_simulate_impact_success_and_lever_breakdown(sim_client):
    payload = {
        "code_module": "AAA",
        "highest_education": "A Level or Equivalent",
        "imd_band": "50-60%",
        "age_band": "0-35",
        "disability": "N",
        "gender": "M",
        "base_submitted": 1,
        "base_credits": 120,
        "base_lead_time": 10,
        "base_attempts": 0,
        "sim_submitted": 2,
        "sim_credits": 60,
        "sim_lead_time": 60,
        "sim_attempts": 0,
    }
    resp = sim_client.post("/api/simulate-impact", json=payload)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert "base" in body and "simulated" in body
    assert "delta_grade" in body and "delta_pass_prob" in body and "delta_dropout" in body
    assert isinstance(body.get("insights"), list) and len(body["insights"]) >= 1

    levers = body["levers"]
    assert len(levers) == 3
    keys = {lv["key"] for lv in levers}
    assert keys == {"submitted", "credits", "lead_time"}
    for lv in levers:
        for field in ("key", "label", "base", "sim", "pass_delta", "grade_delta", "dropout_delta"):
            assert field in lv
    assert body["best_single_lever"] in keys


def test_simulate_impact_missing_fields_returns_400(sim_client):
    r_empty = sim_client.post("/api/simulate-impact", json={})
    assert r_empty.status_code == 400
    b_empty = r_empty.get_json()
    assert b_empty["status"] == "error"
    assert "Missing required fields" in b_empty["message"]

    r_partial = sim_client.post("/api/simulate-impact", json={"code_module": "AAA", "base_submitted": 2})
    assert r_partial.status_code == 400
    assert r_partial.get_json()["status"] == "error"


def test_simulate_impact_out_of_range_returns_400(sim_client):
    base_payload = {
        "code_module": "AAA",
        "base_submitted": 1,
        "base_credits": 120,
        "base_lead_time": 10,
        "sim_submitted": 2,
        "sim_credits": 60,
        "sim_lead_time": 60,
    }

    r_neg = sim_client.post("/api/simulate-impact", json={**base_payload, "sim_credits": -30})
    assert r_neg.status_code == 400
    assert r_neg.get_json()["status"] == "error"

    r_high = sim_client.post("/api/simulate-impact", json={**base_payload, "sim_lead_time": 9999})
    assert r_high.status_code == 400
    assert r_high.get_json()["status"] == "error"


def test_simulate_curve_endpoint(sim_client):
    resp = sim_client.post("/api/simulate-curve", json={
        "code_module": "AAA",
        "lever": "submitted",
        "base_submitted": 1,
        "base_credits": 60,
        "base_lead_time": 30,
        "base_attempts": 0,
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "success"
    assert data["lever"] == "submitted"
    assert len(data["points"]) >= 10

    r_bad = sim_client.post("/api/simulate-curve", json={"code_module": "AAA", "lever": "unknown"})
    assert r_bad.status_code == 400
    assert r_bad.get_json()["status"] == "error"
