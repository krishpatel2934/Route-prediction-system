"""
Model: XGBoost stop-order ranker  +  K-Means area clustering
Justification: XGBoost handles tabular features well, is fast to train/retrain,
and interpretable. K-Means groups nearby stops for geographic efficiency.
The combination gives an "ML-ranked + geo-clustered" route.
"""
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib, json, os

FEATURE_COLS = [
    "hour", "day_of_week_num", "week_number", "is_weekend", "month",
    "total_stops_day", "total_duration_day", "total_travel_day",
    "avg_daily_visits", "avg_travel_time", "completion_rate",
    "avg_visit_duration", "visit_frequency", "avg_traffic",
    "driver_id_enc", "location_id_enc", "region_enc", "traffic_level_enc",
    "latitude", "longitude"
]
TARGET = "stop_order"

def train():
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
    os.makedirs(model_dir, exist_ok=True)
    
    df = pd.read_csv(os.path.join(data_dir, "features.csv")).dropna(subset=FEATURE_COLS + [TARGET])

    X = df[FEATURE_COLS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # ── XGBoost ──────────────────────────────────────────────────
    model = XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds)
    print(f"XGBoost MAE (stop order): {mae:.3f}")
    joblib.dump(model, os.path.join(model_dir, "route_model.pkl"))

    # ── K-Means (geo clustering for weekly grouping) ──────────────
    locs = pd.read_csv(os.path.join(data_dir, "locations.csv"))
    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans.fit(locs[["latitude","longitude"]])
    locs["cluster"] = kmeans.labels_
    locs.to_csv(os.path.join(data_dir, "locations_clustered.csv"), index=False)
    joblib.dump(kmeans, os.path.join(model_dir, "kmeans.pkl"))
    print("K-Means clustering done")

    # Save feature list for inference
    with open(os.path.join(model_dir, "feature_cols.json"),"w") as f:
        json.dump(FEATURE_COLS, f)

    # Save metrics
    metrics = {"mae": round(float(mae), 4), "n_train": len(X_train)}
    with open(os.path.join(model_dir, "metrics.json"),"w") as f:
        json.dump(metrics, f)
    print("Model artifacts saved to model/")

if __name__ == "__main__":
    train()