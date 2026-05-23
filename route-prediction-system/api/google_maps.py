import os, requests, functools
from typing import List, Tuple
from dotenv import load_dotenv

load_dotenv()
GMAPS_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "")

# Simple in-memory cache to avoid redundant API calls (bonus task!)
@functools.lru_cache(maxsize=512)
def get_distance_matrix(origins: tuple, destinations: tuple) -> dict:
    """Cached Distance Matrix API call."""
    if not GMAPS_KEY:
        # Return mock data if no key provided
        n = len(origins)
        return {
            "rows": [{"elements": [{"duration": {"value": 600 + i*120},
                                    "distance": {"value": 5000 + i*1000},
                                    "status": "OK"}
                                   for i in range(n)]}
                     for _ in range(n)]
        }
    url = "https://maps.googleapis.com/maps/api/distancematrix/json"
    params = {
        "origins":      "|".join(origins),
        "destinations": "|".join(destinations),
        "key":          GMAPS_KEY,
        "departure_time": "now",
        "traffic_model":  "best_guess"
    }
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    return resp.json()


def get_travel_times(coords: List[Tuple[float,float]]) -> List[List[int]]:
    """Returns NxN matrix of travel times in seconds."""
    coord_strs = tuple(f"{lat},{lng}" for lat, lng in coords)
    data  = get_distance_matrix(coord_strs, coord_strs)
    n     = len(coords)
    matrix = []
    for row in data.get("rows", []):
        matrix.append([
            el.get("duration", {}).get("value", 999999)
            for el in row.get("elements", [])
        ])
    return matrix if matrix else [[0]*n for _ in range(n)]


def geocode(address: str) -> Tuple[float, float]:
    """Convert address → (lat, lng)."""
    if not GMAPS_KEY:
        return (18.5, 73.8)
    url = "https://maps.googleapis.com/maps/api/geocode/json"
    resp = requests.get(url, params={"address": address, "key": GMAPS_KEY}, timeout=10)
    result = resp.json().get("results", [{}])[0]
    loc = result.get("geometry", {}).get("location", {})
    return (loc.get("lat", 0), loc.get("lng", 0))


def nearby_places(lat: float, lng: float, radius: int = 1000) -> list:
    """Places API: find nearby stores/businesses."""
    if not GMAPS_KEY:
        return []
    url = "https://maps.googleapis.com/maps/api/place/nearbysearch/json"
    resp = requests.get(url, params={
        "location": f"{lat},{lng}", "radius": radius,
        "type": "store", "key": GMAPS_KEY
    }, timeout=10)
    return resp.json().get("results", [])