import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib, os

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    # ── Time features ──────────────────────────────────────────────
    df["hour"]         = pd.to_datetime(df["visit_time"], format="%H:%M").dt.hour
    df["day_of_week_num"] = df["date"].dt.dayofweek        # 0=Mon
    df["week_number"]  = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"]   = (df["day_of_week_num"] >= 5).astype(int)
    df["month"]        = df["date"].dt.month

    # ── Route features ─────────────────────────────────────────────
    grp = df.groupby(["driver_id", "date"])
    df["total_stops_day"]    = grp["stop_order"].transform("max")
    df["total_duration_day"] = grp["visit_duration"].transform("sum")
    df["total_travel_day"]   = grp["travel_time_min"].transform("sum")

    # ── Driver features ────────────────────────────────────────────
    driver_stats = (df.groupby("driver_id")
                      .agg(avg_daily_visits=("stop_order","mean"),
                           avg_travel_time=("travel_time_min","mean"),
                           completion_rate=("completed","mean"))
                      .reset_index())
    df = df.merge(driver_stats, on="driver_id", how="left")

    # ── Location features ──────────────────────────────────────────
    loc_stats = (df.groupby("location_id")
                   .agg(avg_visit_duration=("visit_duration","mean"),
                        visit_frequency=("location_id","count"),
                        avg_traffic=("traffic_level",
                                     lambda x: x.map({"Low":1,"Medium":2,"High":3}).mean()))
                   .reset_index())
    df = df.merge(loc_stats, on="location_id", how="left")

    # ── Encode categoricals ───────────────────────────────────────
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
    os.makedirs(model_dir, exist_ok=True)
    for col in ["driver_id", "location_id", "region", "traffic_level"]:
        le = LabelEncoder()
        df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
        joblib.dump(le, os.path.join(model_dir, f"le_{col}.pkl"))

    return df

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    df = pd.read_csv(os.path.join(data_dir, "trip_data.csv"))
    df_feat = build_features(df)
    df_feat.to_csv(os.path.join(data_dir, "features.csv"), index=False)
    print(f"Feature matrix: {df_feat.shape}")