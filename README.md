# 🗺️ AI Route Prediction System

An AI-powered route optimization system that predicts the best route sequence for field sales drivers on a daily and weekly basis. Built with FastAPI, XGBoost, and Google Maps APIs.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Running the API](#running-the-api)
- [API Endpoints](#api-endpoints)
- [Running with Docker](#running-with-docker)
- [Running Tests](#running-tests)
- [Model Approach](#model-approach)
- [Google Maps Integration](#google-maps-integration)
- [Environment Variables](#environment-variables)

---

## 📌 Project Overview

A field sales company has drivers visiting multiple stores every day. Drivers often plan routes manually, causing extra fuel cost, more travel time, and missed visits.

This system learns from historical trip data and recommends:
- ✅ Optimal order of locations to visit
- ✅ Expected travel duration
- ✅ Daily and weekly route schedules
- ✅ Route confidence score

---

## ✨ Features

- **Daily Route Prediction** — Recommends the best stop order for a given day
- **Weekly Route Prediction** — Distributes locations across the week by geographic cluster
- **Route Confidence Score** — ML-based confidence rating for each recommendation
- **ETA Prediction** — Estimated total travel time for the route
- **Google Maps Integration** — Distance Matrix API with LRU caching to reduce API calls
- **Background Model Retraining** — Retrain without downtime via `/retrain` endpoint
- **Auto-generated API Docs** — Swagger UI at `/docs`
- **Docker Support** — One-command deployment

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI |
| ML Model | XGBoost, scikit-learn, K-Means |
| Database | SQLite (easily swappable to PostgreSQL) |
| Maps | Google Maps Distance Matrix API, Places API |
| Testing | pytest, httpx |
| Deployment | Docker |

---

## 📁 Project Structure

```
route-prediction-system/
├── data/
│   ├── trip_data.csv           # Generated synthetic dataset (9997+ records)
│   ├── locations.csv           # 55 store locations
│   ├── locations_clustered.csv # Locations with K-Means cluster labels
│   ├── features.csv            # Engineered feature matrix
│   └── routes.db               # SQLite database
│
├── model/
│   ├── route_model.pkl         # Trained XGBoost model
│   ├── kmeans.pkl              # K-Means clustering model
│   ├── feature_cols.json       # Feature column list for inference
│   ├── metrics.json            # Model evaluation metrics
│   └── le_*.pkl                # Label encoders for categorical features
│
├── api/
│   ├── main.py                 # FastAPI app + all endpoints
│   ├── route_optimizer.py      # Daily & weekly prediction logic
│   └── google_maps.py          # Google Maps API integration (with cache)
│
├── scripts/
│   ├── generate_data.py        # Synthetic dataset generator
│   ├── feature_engineering.py  # Feature creation pipeline
│   └── train_model.py          # Model training script
│
├── tests/
│   └── test_api.py             # Unit tests for all endpoints
│
├── notebooks/                  # Jupyter notebooks for EDA (optional)
├── README.md
├── requirements.txt
├── .env.example
└── Dockerfile
```

---

## ⚙️ Setup & Installation

### Prerequisites

- Python 3.9 or higher
- pip

### Step 1 — Clone the Repository

```bash
git clone https://github.com/your-username/ai-route-prediction-system.git
cd ai-route-prediction-system
```

### Step 2 — Create a Virtual Environment (Recommended)

```bash
python -m venv .venv

# On Windows
.venv\Scripts\activate

# On Mac/Linux
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Set Up Environment Variables

```bash
cp .env.example .env
```

Edit `.env` and add your Google Maps API key (optional — mock fallback works without it):

```env
GOOGLE_MAPS_API_KEY=your_api_key_here
```

### Step 5 — Generate Data & Train the Model

Run these three scripts in order:

```bash
# Generate 9997+ synthetic trip records
python route-prediction-system/scripts/generate_data.py

# Build feature matrix
python route-prediction-system/scripts/feature_engineering.py

# Train XGBoost + K-Means models
python route-prediction-system/scripts/train_model.py
```

Expected output after training:
```
Generated 9997 trip records
Feature matrix: (9997, 31)
XGBoost MAE (stop order): 0.342
K-Means clustering done
Model artifacts saved to model/
```

---

## 🚀 Running the API

```bash
uvicorn route-prediction-system.api.main:app --reload --port 8000
```

The API will be live at: **http://127.0.0.1:8000**

Interactive API docs (Swagger UI): **http://127.0.0.1:8000/docs**

---

## 📡 API Endpoints

### `GET /health`
Check if the server and model are running.

```bash
curl http://127.0.0.1:8000/health
```

Response:
```json
{
  "status": "ok",
  "model_ready": true,
  "data_ready": true
}
```

---

### `POST /predict/daily`
Predict the optimal route for a driver on a specific day.

**Request:**
```json
{
  "driver_id": "D1",
  "date": "2026-05-20",
  "locations": ["Store_A_0", "Store_B_0", "Store_C_0", "Store_D_0"]
}
```

**Response:**
```json
{
  "recommended_route": ["Store_A_0", "Store_C_0", "Store_B_0", "Store_D_0"],
  "predicted_time": "0.7 hours",
  "confidence": 0.85,
  "stop_count": 4,
  "total_distance_km": 12.4
}
```

---

### `POST /predict/weekly`
Predict a full weekly schedule for a driver.

**Request:**
```json
{
  "driver_id": "D1",
  "week": "2026-W20"
}
```

**Response:**
```json
{
  "monday": ["Store_A_0", "Store_B_0", "Store_C_0"],
  "tuesday": ["Store_D_0", "Store_E_0"],
  "wednesday": ["Store_F_0", "Store_G_0"],
  "thursday": ["Store_H_0", "Store_I_0"],
  "friday": ["Store_J_0"],
  "weekly_distance": "187.5km",
  "week": "2026-W20",
  "driver_id": "D1"
}
```

---

### `POST /retrain`
Retrain the model in the background (non-blocking).

```bash
curl -X POST http://127.0.0.1:8000/retrain
```

Response:
```json
{
  "message": "Retraining started in background"
}
```

---

### `GET /metrics`
Get the latest model evaluation metrics.

```bash
curl http://127.0.0.1:8000/metrics
```

Response:
```json
{
  "mae": 0.342,
  "n_train": 7997
}
```

---

## 🐳 Running with Docker

### Build the Image

```bash
docker build -t route-predictor .
```

This automatically generates data and trains the model during the build.

### Run the Container

```bash
# Without Google Maps API key (uses mock fallback)
docker run -p 8000:8000 route-predictor

# With Google Maps API key
docker run -p 8000:8000 -e GOOGLE_MAPS_API_KEY=your_key_here route-predictor
```

API will be available at **http://localhost:8000**

---

## 🧪 Running Tests

```bash
pytest route-prediction-system/tests/ -v
```

Expected output:
```
route-prediction-system/tests/test_api.py::test_health               PASSED
route-prediction-system/tests/test_api.py::test_daily_prediction     PASSED
route-prediction-system/tests/test_api.py::test_weekly_prediction    PASSED
route-prediction-system/tests/test_api.py::test_retrain              PASSED

4 passed in 7.25s
```

---

## 🤖 Model Approach

### Why XGBoost + K-Means?

**XGBoost** is used to predict the optimal stop order (rank) for each location given:
- Driver's historical patterns
- Time of day and day of week
- Location-level features (visit frequency, traffic category)
- Route-level aggregates (total stops, total travel time)

**K-Means Clustering** groups nearby stores geographically (5 clusters). For weekly scheduling, each cluster is assigned to a weekday — ensuring drivers stay within one area per day, reducing unnecessary cross-city travel.

This combination was chosen because:
- XGBoost handles tabular features very well with minimal preprocessing
- Fast to train and retrain on new data
- K-Means is efficient for geographic grouping
- Together they cover both ML ranking and spatial optimization

### Feature Categories

| Category | Features |
|---|---|
| Time | Hour, day of week, week number, weekend flag, month |
| Route | Total stops, total duration, total travel time |
| Driver | Average daily visits, average travel time, completion rate |
| Location | Visit frequency, average duration, traffic category, region |

---

## 🗺️ Google Maps Integration

The system integrates three Google Maps APIs:

- **Distance Matrix API** — Gets real travel times between all stop pairs
- **Places API (Nearby Search)** — Finds stores near a location
- **Geocoding API** — Converts addresses to coordinates

### API Call Caching

All Distance Matrix calls are cached using Python's `lru_cache` to avoid duplicate API calls for the same set of locations. This keeps costs near zero during normal operation.

### Running Without an API Key

A mock fallback is built in. If `GOOGLE_MAPS_API_KEY` is not set, the system returns realistic synthetic travel times. All endpoints work normally.

To enable live Google Maps data, add your key to `.env`:
```env
GOOGLE_MAPS_API_KEY=your_key_here
```

---

## 🔐 Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_MAPS_API_KEY` | Optional | Google Maps Platform API key |
| `DATABASE_URL` | Optional | Database URL (default: SQLite) |
| `DEBUG` | Optional | Enable debug mode (true/false) |

---

## 📊 Evaluation Coverage

| Criteria | Implementation |
|---|---|
| Code Quality | Modular structure, type hints, docstrings |
| Google API Integration | Distance Matrix + Places + Geocoding + LRU cache |
| Feature Engineering | 31 features across time, route, driver, location |
| Model Approach | XGBoost ranker + K-Means geo clustering (justified above) |
| API Implementation | All 4 required endpoints + `/metrics` bonus |
| Documentation | This README + Swagger UI at `/docs` |
| Scalability | Background retraining, API caching, SQLite→PostgreSQL ready |
| Bonus | Docker, unit tests, API caching, confidence score, ETA |

---

## 👨💻 Author

Built as part of an AI Developer internship assignment.