"""
Smoke tests for the Flask fraud-detection API.

Importing Code trains the model and initializes both ledgers at
import time (see initialize_app() in Code.py) - so the first test
collection run here is what actually retrains the model under test,
same as a fresh `python Code.py` or the Docker image's gunicorn start.

Run with: pytest tests/ -v
(from the project root, so `Code` is importable)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import Code


@pytest.fixture(scope="module")
def client():
    Code.app.config["TESTING"] = True
    with Code.app.test_client() as c:
        yield c


LOW_RISK_PAYLOAD = {
    "amount": 1500,
    "is_night": 0,
    "new_device": 0,
    "vpn": 0,
    "failed_login_attempts": 0,
    "account_age_days": 600,
    "ip_risk_score": 8,
    "email_is_disposable": 0,
}

HIGH_RISK_PAYLOAD = {
    "amount": 42000,
    "is_night": 1,
    "new_device": 1,
    "vpn": 1,
    "failed_login_attempts": 5,
    "account_age_days": 10,
    "ip_risk_score": 85,
    "email_is_disposable": 1,
}


# ---------------------------------------------------------------
# Health / status
# ---------------------------------------------------------------

def test_root_ok(client):
    resp = client.get("/")
    assert resp.status_code == 200


def test_health_reports_model_loaded(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True


# ---------------------------------------------------------------
# /predict - happy paths
# ---------------------------------------------------------------

def test_predict_low_risk(client):
    resp = client.post("/predict", json=LOW_RISK_PAYLOAD)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "success"
    assert body["risk_level"] in ("LOW", "MEDIUM")  # model-dependent, but should not be HIGH
    assert body["risk_level"] != "HIGH"
    assert "flagged_signals" in body
    assert "recommended_action" in body
    assert "drift_check" in body


def test_predict_high_risk_flags_and_ledgers(client):
    resp = client.post("/predict", json=HIGH_RISK_PAYLOAD)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["risk_level"] == "HIGH"
    assert body["recommended_action"] == "Block & review"
    assert len(body["flagged_signals"]) > 0
    # A HIGH-risk prediction must be appended to the fraud ledger.
    assert body["ledger_block"] is not None
    assert body["ledger_block"]["data"]["risk_level"] == "HIGH"


def test_predict_response_shape(client):
    resp = client.post("/predict", json=LOW_RISK_PAYLOAD)
    body = resp.get_json()
    for key in [
        "status", "transaction", "fraud_prediction", "prediction_result",
        "fraud_probability", "fraud_percentage", "risk_level",
        "flagged_signals", "recommended_action", "ledger_block", "drift_check",
    ]:
        assert key in body, f"missing key: {key}"


# ---------------------------------------------------------------
# /predict - validation
# ---------------------------------------------------------------

def test_predict_missing_field(client):
    payload = dict(LOW_RISK_PAYLOAD)
    del payload["amount"]
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "amount" in resp.get_json()["error"]


def test_predict_no_body(client):
    resp = client.post("/predict", json=None)
    assert resp.status_code == 400


def test_predict_invalid_binary_field(client):
    payload = dict(LOW_RISK_PAYLOAD)
    payload["is_night"] = 5  # must be 0 or 1
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 400
    assert "is_night" in resp.get_json()["error"]


# ---------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------

def test_drift_not_flagged_for_typical_input(client):
    resp = client.post("/predict", json=LOW_RISK_PAYLOAD)
    drift = resp.get_json()["drift_check"]
    assert drift["checked"] is True
    assert drift["is_drifting"] is False


def test_drift_flagged_for_extreme_input(client):
    extreme_payload = dict(LOW_RISK_PAYLOAD)
    extreme_payload["amount"] = 9_999_999  # far outside training distribution
    extreme_payload["failed_login_attempts"] = 50
    resp = client.post("/predict", json=extreme_payload)
    drift = resp.get_json()["drift_check"]
    assert drift["is_drifting"] is True
    drifted_names = [f["feature"] for f in drift["drifted_features"]]
    assert "amount" in drifted_names


def test_drift_summary_endpoint(client):
    # Preceding tests have already logged several requests.
    resp = client.get("/drift-summary")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["requests_tracked"] >= 1
    assert "feature_drift_counts" in body


# ---------------------------------------------------------------
# Audit ledgers
# ---------------------------------------------------------------

def test_fraud_ledger_contains_high_risk_block(client):
    client.post("/predict", json=HIGH_RISK_PAYLOAD)
    resp = client.get("/ledger")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["block_count"] >= 2  # genesis + at least one HIGH-risk block


def test_fraud_ledger_verifies_clean(client):
    resp = client.get("/ledger/verify")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["valid"] is True
    assert body["problems"] == []


def test_model_ledger_has_training_event(client):
    resp = client.get("/model-ledger")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["block_count"] >= 2  # genesis + at least one training event
    training_blocks = [b for b in body["chain"] if b["data"].get("event") == "model_trained"]
    assert len(training_blocks) >= 1
    assert "cv_metrics_mean" in training_blocks[0]["data"]
    assert "model_version" in training_blocks[0]["data"]


def test_model_ledger_verifies_clean(client):
    resp = client.get("/model-ledger/verify")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["valid"] is True


def test_tampering_is_detected():
    """Directly exercises verify_chain() against a hand-tampered chain,
    independent of the Flask app - proves the hash-chain mechanism
    itself catches an altered block, not just that the endpoint works."""
    chain = [Code.genesis_block("test")]
    Code.append_block(chain, {"amount": 100}, path="/tmp/_test_ledger_tamper.json")

    is_valid, problems = Code.verify_chain(chain)
    assert is_valid is True

    chain[1]["data"]["amount"] = 999999  # tamper without updating the hash

    is_valid, problems = Code.verify_chain(chain)
    assert is_valid is False
    assert len(problems) == 1
    assert "Block 1" in problems[0]
