import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import sqlite3, os

random.seed(42)
np.random.seed(42)

# --- Config ---
DRIVERS = [f"D{i}" for i in range(1, 12)]          # 11 drivers
NUM_LOCATIONS = 55                                   # 55 stores
START_DATE = datetime(2025, 11, 1)
END_DATE   = datetime(2026, 4, 30)

# --- Generate Locations (around Mumbai/Pune region) ---
locations = []
for i in range(NUM_LOCATIONS):
    locations.append({
        "location_id": f"Store_{chr(65 + i % 26)}_{i // 26}",
        "name": f"Store {i+1}",
        "latitude":  18.5 + random.uniform(-0.5, 0.5),
        "longitude": 73.8 + random.uniform(-0.5, 0.5),
        "region":    random.choice(["North", "South", "East", "West", "Central"]),
        "store_type": random.choice(["Retail", "Wholesale", "Pharmacy", "Grocery"])
    })
loc_df = pd.DataFrame(locations)

# Create data directory if it doesn't exist
data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(data_dir, exist_ok=True)

loc_df.to_csv(os.path.join(data_dir, "locations.csv"), index=False)

# --- Generate Trip Records ---
records = []
current_date = START_DATE

while current_date <= END_DATE:
    if current_date.weekday() < 5:   # weekdays only
        for driver in DRIVERS:
            num_stops = random.randint(4, 10)
            day_locs  = random.sample(locations, num_stops)
            visit_time = datetime(current_date.year, current_date.month,
                                  current_date.day, 8, 30)
            for stop_order, loc in enumerate(day_locs):
                duration = random.randint(10, 45)
                records.append({
                    "driver_id":       driver,
                    "date":            current_date.strftime("%Y-%m-%d"),
                    "day_of_week":     current_date.strftime("%A"),
                    "stop_order":      stop_order + 1,
                    "location_id":     loc["location_id"],
                    "latitude":        loc["latitude"],
                    "longitude":       loc["longitude"],
                    "region":          loc["region"],
                    "visit_time":      visit_time.strftime("%H:%M"),
                    "visit_duration":  duration,
                    "travel_time_min": random.randint(5, 40) if stop_order > 0 else 0,
                    "traffic_level":   random.choice(["Low", "Medium", "High"]),
                    "completed":       random.choice([1, 1, 1, 0])  # 75% completion
                })
                visit_time += timedelta(minutes=duration + random.randint(10, 40))
    current_date += timedelta(days=1)

df = pd.DataFrame(records)
print(f"Generated {len(df)} trip records")  # should be 1000+

# Save CSV + SQLite
df.to_csv(os.path.join(data_dir, "trip_data.csv"), index=False)
conn = sqlite3.connect(os.path.join(data_dir, "routes.db"))
df.to_sql("trips", conn, if_exists="replace", index=False)
loc_df.to_sql("locations", conn, if_exists="replace", index=False)
conn.close()
print("Saved to data/trip_data.csv and data/routes.db")