import pytest
import sys
import os
from fastapi.testclient import TestClient

# Add the parent directory to the path so we can import the API
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from api.main import app

client = TestClient(app)

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_daily_prediction():
    payload = {
        "driver_id": "D1",
        "date": "2026-05-20",
        "locations": ["Store_A_0", "Store_B_0", "Store_C_0", "Store_D_0"]
    }
    r = client.post("/predict/daily", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "recommended_route" in data
    assert "predicted_time" in data
    assert "confidence" in data

def test_weekly_prediction():
    payload = {"driver_id": "D1", "week": "2026-W20"}
    r = client.post("/predict/weekly", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert "monday" in data
    assert "weekly_distance" in data

def test_retrain():
    r = client.post("/retrain")
    assert r.status_code == 200