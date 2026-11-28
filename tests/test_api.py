"""Tests for the API. TestClient calls the app directly - no server needed."""
import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


# A realistic input, in the style of the real data
VALID_PAYLOAD = {
    "nearby_shops": 96,
    "days_to_salary": 12,
    "footfall_index": 41,
    "distance_to_market_km": 3.54,
    "avg_ticket_rs": 4617,
    "other_atms_1km": 1,
    "atm_type": "standalone",
    "area": "Market",
}


def test_home(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["model"] == "atm-cash-prediction"


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_prediction(client):
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200

    result = response.json()
    assert result["unit"] == "thousand INR"
    # a real withdrawal is a positive number of a sensible size
    assert 0 < result["predicted_withdrawal_thousand_rs"] < 5000


def test_rule1_too_many_shops_rejected(client):
    # Client rule 1: nearby_shops above 200 is impossible -> 422
    response = client.post("/predict", json={**VALID_PAYLOAD, "nearby_shops": 201})
    assert response.status_code == 422


def test_rule2_negative_atm_count_rejected(client):
    # Client rule 2: other_atms_1km below 0 is a typing mistake -> 422
    response = client.post("/predict", json={**VALID_PAYLOAD, "other_atms_1km": -1})
    assert response.status_code == 422


def test_missing_field_rejected(client):
    payload = dict(VALID_PAYLOAD)
    del payload["area"]
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_messy_categories_are_cleaned(client):
    # "market" and "Sta." should be treated exactly like "Market" and "standalone"
    clean = client.post("/predict", json=VALID_PAYLOAD).json()
    messy = client.post(
        "/predict", json={**VALID_PAYLOAD, "area": " market ", "atm_type": "Sta."}
    ).json()
    assert messy == clean


def test_unknown_category_is_rejected(client):
    # A value the model has never seen must be rejected, not silently guessed
    response = client.post("/predict", json={**VALID_PAYLOAD, "area": "Airport"})
    assert response.status_code == 422


def test_extra_field_rejected(client):
    # Extra fields that are not part of the schema must be rejected -> 422
    response = client.post("/predict", json={**VALID_PAYLOAD, "extra_field": "value"})
    assert response.status_code == 422
