from fastapi.testclient import TestClient
from src.predict import app

client = TestClient(app)


def test_health() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_schema_and_threshold() -> None:
    payload = {
        "model_name": "model1",
        "features": {
            "err_roll24_sum": 2.0,
            "hours_since_maint": 180.0,
        },
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert {"fail_prob_24h", "alert_24h", "threshold_used"} <= set(body.keys())
    assert isinstance(body["alert_24h"], bool)