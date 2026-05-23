from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import subprocess, json, os
from .route_optimizer import predict_daily_route, predict_weekly_route

app = FastAPI(
    title="AI Route Prediction API",
    description="Predicts optimized delivery routes for field sales drivers",
    version="1.0.0"
)

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ── Schemas ────────────────────────────────────────────────────────────────
class DailyRequest(BaseModel):
    driver_id: str
    date: str
    locations: List[str]

class WeeklyRequest(BaseModel):
    driver_id: str
    week: str   # e.g. "2026-W20"

# ── Endpoints ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_ok = os.path.exists(os.path.join(base_dir, "model", "route_model.pkl"))
    data_ok  = os.path.exists(os.path.join(base_dir, "data", "trip_data.csv"))
    return {"status": "ok", "model_ready": model_ok, "data_ready": data_ok}


@app.post("/predict/daily")
def daily_prediction(req: DailyRequest):
    try:
        result = predict_daily_route(req.driver_id, req.date, req.locations)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/weekly")
def weekly_prediction(req: WeeklyRequest):
    try:
        result = predict_weekly_route(req.driver_id, req.week)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/retrain")
def retrain_model(background_tasks: BackgroundTasks):
    def _retrain():
        import sys
        base_dir = os.path.dirname(os.path.dirname(__file__))
        # Use the same Python executable that's running the current process
        python_exe = sys.executable
        subprocess.run([python_exe, os.path.join(base_dir, "scripts", "feature_engineering.py")], check=True)
        subprocess.run([python_exe, os.path.join(base_dir, "scripts", "train_model.py")], check=True)
    background_tasks.add_task(_retrain)
    return {"message": "Retraining started in background"}


@app.get("/metrics")
def get_metrics():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    path = os.path.join(base_dir, "model", "metrics.json")
    if not os.path.exists(path):
        raise HTTPException(404, "No metrics found. Train model first.")
    with open(path) as f:
        return json.load(f)