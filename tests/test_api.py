from fastapi.testclient import TestClient

from app import main


class FakeModel:
    def __init__(self):
        self.calls = 0

    def predict(self, features):
        self.calls += 1
        assert len(features) == 1
        return [1234.5]


def valid_request():
    return {
        "cards_attached": 100,
        "working_hours": 8,
        "biometric_failures": 2,
        "temp_c": 25.0,
        "stock_kg_morning": 1500.0,
        "days_to_month_end": 10,
        "shop_area": "urban",
        "block": "Block North",
    }


def test_health_and_prediction(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(main, "model", fake)
    client = TestClient(main.app)

    assert client.get("/health").json() == {"status": "ok"}
    response = client.post("/predict", json=valid_request())

    assert response.status_code == 200
    assert response.json() == {"prediction": 1234.5}
    assert fake.calls == 1


def test_client_rules_reject_invalid_values_before_model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(main, "model", fake)
    client = TestClient(main.app)

    too_many_hours = valid_request()
    too_many_hours["working_hours"] = 20.1
    too_few_cards = valid_request()
    too_few_cards["cards_attached"] = 99

    assert client.post("/predict", json=too_many_hours).status_code == 422
    assert client.post("/predict", json=too_few_cards).status_code == 422
    assert fake.calls == 0


def test_prediction_rejects_fields_outside_contract():
    request = valid_request()
    request["date"] = "2026-09-01"
    response = TestClient(main.app).post("/predict", json=request)

    assert response.status_code == 422
