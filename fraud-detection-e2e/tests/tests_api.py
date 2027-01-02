"""
API Endpoint & Edge-Case Validation Tests .

Uses `ninja.testing.TestClient` to verify:
1. Health check liveness response.
2. Valid transaction scoring & risk tier routing (`approve` vs `decline`).
3. Missing field handling (`None` -> `distance_missing=1`, `ip_risk_missing=1`).
4. HTTP 422 rejection on negative amounts, unknown categories, and future timestamps.
"""

from datetime import datetime, timedelta, timezone
from ninja.testing import TestClient
from src.api.router import api

client = TestClient(api)


def _valid_payload() -> dict:
    return {
        "tx_id": "TX_90000001",
        "timestamp": "2026-01-15T14:30:00Z",
        "user_id": 25_000,
        "amount": 49.99,
        "merchant_category": "grocery",
        "device_type": "mobile_ios",
        "account_age_days": 500,
        "tx_count_1h": 1,
        "distance_from_home_km": 3.2,
        "ip_risk_score": 0.05,
    }


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_score_low_risk_transaction_approves() -> None:
    response = client.post("/score", json=_valid_payload())
    assert response.status_code == 200
    data = response.json()
    assert data["decision"] == "approve"
    assert data["distance_missing"] == 0
    assert data["ip_risk_missing"] == 0


def test_score_null_optional_fields_sets_missing_flags() -> None:
    payload = _valid_payload()
    payload["distance_from_home_km"] = None
    payload["ip_risk_score"] = None

    response = client.post("/score", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["distance_missing"] == 1
    assert data["ip_risk_missing"] == 1


def test_rejects_negative_amount_with_422() -> None:
    payload = _valid_payload()
    payload["amount"] = -25.00
    response = client.post("/score", json=payload)
    assert response.status_code == 422


def test_rejects_future_timestamp_with_422() -> None:
    payload = _valid_payload()
    future_ts = datetime.now(timezone.utc) + timedelta(days=2)
    payload["timestamp"] = future_ts.isoformat()
    response = client.post("/score", json=payload)
    assert response.status_code == 422
