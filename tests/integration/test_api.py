"""Integration tests for protected prediction API endpoints."""

import pytest
from fastapi.testclient import TestClient

from rovika.api.main import app
from rovika.core.config import get_settings


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def api_headers():
    api_key = get_settings().api_key.get_secret_value()
    return {"x-api-key": api_key}


@pytest.fixture
def customer_payload():
    return {
        "employee_count": 120,
        "monthly_fee": 2500,
        "seats_purchased": 150,
        "seats_active": 110,
        "usage_hours_30d": 320,
        "industry": "Technology",
        "region": "South",
        "country": "India",
        "plan_type": "Enterprise",
        "contract_type": "Annual",
    }


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_prediction_rejects_missing_api_key(client, customer_payload):
    response = client.post("/predict/churn", json={
        **customer_payload,
        "payment_delays_90d": 2,
        "support_tickets_90d": 4,
        "inactivity_days": 15,
    })
    assert response.status_code == 401


def test_prediction_rejects_invalid_api_key(client, customer_payload):
    response = client.post(
        "/predict/churn",
        json={
            **customer_payload,
            "payment_delays_90d": 2,
            "support_tickets_90d": 4,
            "inactivity_days": 15,
        },
        headers={"x-api-key": "invalid-test-key"},
    )
    assert response.status_code == 401


def test_churn_prediction(client, api_headers, customer_payload):
    response = client.post(
        "/predict/churn",
        json={
            **customer_payload,
            "payment_delays_90d": 2,
            "support_tickets_90d": 4,
            "inactivity_days": 15,
        },
        headers=api_headers,
    )
    assert response.status_code == 200
    assert response.json()["churn_prediction"] in [0, 1]
    assert 0 <= response.json()["churn_probability"] <= 1


def test_revenue_prediction(client, api_headers, customer_payload):
    response = client.post(
        "/predict/revenue",
        json={**customer_payload, "customer_tenure_days": 730},
        headers=api_headers,
    )
    assert response.status_code == 200
    assert isinstance(response.json()["predicted_revenue"], (int, float))


def test_segmentation_prediction(client, api_headers, customer_payload):
    response = client.post(
        "/predict/segmentation",
        json=customer_payload,
        headers=api_headers,
    )
    assert response.status_code == 200
    assert isinstance(response.json()["segment"], int)


def test_ticket_prediction(client, api_headers):
    response = client.post(
        "/predict/ticket",
        json={
            "ticket_text": (
                "Unable to access the dashboard after payment. "
                "Please help urgently."
            )
        },
        headers=api_headers,
    )
    assert response.status_code == 200

    result = response.json()
    assert set(result) == {"category", "priority", "sentiment", "intent"}


def test_ticket_prediction_rejects_empty_text(client, api_headers):
    response = client.post(
        "/predict/ticket",
        json={"ticket_text": ""},
        headers=api_headers,
    )
    assert response.status_code == 422


def test_churn_prediction_rejects_missing_features(
    client,
    api_headers,
    customer_payload,
):
    customer_payload.pop("employee_count")

    response = client.post(
        "/predict/churn",
        json={
            **customer_payload,
            "payment_delays_90d": 2,
            "support_tickets_90d": 4,
            "inactivity_days": 15,
        },
        headers=api_headers,
    )
    assert response.status_code == 422
