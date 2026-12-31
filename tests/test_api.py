from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_high_risk_customer():
    payload = {
        "tenure_months": 2,
        "monthly_charges": 105.0,
        "support_tickets": 5,
        "contract_type": "Month-to-Month",
        "payment_method": "Electronic Check",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)
    assert body["risk_tier"] in ("low", "medium", "high")


def test_predict_rejects_invalid_contract():
    payload = {
        "tenure_months": 12,
        "monthly_charges": 50.0,
        "support_tickets": 0,
        "contract_type": "Lifetime",
        "payment_method": "Credit Card",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
