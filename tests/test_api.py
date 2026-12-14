from fastapi.testclient import TestClient
from streamlit import metric
from api.app import app

def test_health_and_metadata_endpoints():
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json() == {"status": "healthy", "model_loaded": True}

        stations_resp = client.get("/stations")
        assert stations_resp.status_code == 200
        stations = stations_resp.json()
        assert len(stations) > 0
        assert "station_id" in stations[0]

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "lightgbm" in metrics_resp.json()

def test_predict_endpoint_valid_payload():
    with TestClient(app) as client:
        stations = client.get("/stations").json()
        sample_station_id = stations[0]["station_id"]

        payload = {
            "station_id": sample_station_id,
            "hour": 8,
            "day_of_week": 1,
            "temp_c": 14.0,
            "precip_mm": 0.0,
            "wind_kmh": 12.0,
            "humidity_pct": 55.0,
            "lag_1h": 15.0,
            "lag_2h": 11.0,
            "lag_3h": 8.0,
            "lag_24h": 14.0,
            "lag_168h": 13.0,
            "base_price": 1.00,
        }

        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        body = resp.json()

        assert body["station_id"] == sample_station_id
        assert body["predicted_base_demand"] >= 0.0
        assert 0.85 <= body["pricing"]["recommended_multiplier"] <= 1.75
        assert len(body["feature_drivers"]) == 6

def test_predict_rejects_invalid_inputs():
    with TestClient(app) as client:
        # Invalid hour (25) -> 422 Unprecessable Entity
        bad_hour = {
            "station_id": "31623",
            "hour": 25,
            "day_of_week": 1,
            "temp_c": 14.0,
            "lag_1h": 10.0,
            "lag_2h": 10.0,
            "lag_3h": 10.0,
            "lag_24h": 10.0,
            "lag_168h": 10.0,
        }
        assert client.post("/predict", json=bad_hour).status_code == 422

        # Unknown station_id -> 400 Bad Request
        unknown_station = {**bad_hour, "hour": 8, "station_id": "99999999"}
        assert client.post("/predict", json=unknown_station).status_code == 400

