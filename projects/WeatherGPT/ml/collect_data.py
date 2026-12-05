"""Collect historical hourly weather observations from Open-Meteo Archive API (CC BY 4.0)."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "hyderabad_hourly_2023_2025.csv"


def fetch_historical_hourly(
    *,
    latitude: float = 17.3850,
    longitude: float = 78.4867,
    start_date: str = "2023-01-01",
    end_date: str = "2025-12-31",
    timezone: str = "Asia/Kolkata",
    output_path: Path = DEFAULT_OUTPUT,
) -> Path:
    """Download historical hourly data from Open-Meteo Archive API and write CSV."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": timezone,
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=(10, 45))
    response.raise_for_status()
    payload = response.json()
    hourly = payload.get("hourly") or {}
    if "time" not in hourly or not hourly["time"]:
        raise ValueError("Open-Meteo Archive API returned no hourly records.")

    df = pd.DataFrame(hourly)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch historical weather data from Open-Meteo Archive API.")
    parser.add_argument("--lat", type=float, default=17.3850)
    parser.add_argument("--lon", type=float, default=78.4867)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2025-12-31")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    saved = fetch_historical_hourly(
        latitude=args.lat,
        longitude=args.lon,
        start_date=args.start_date,
        end_date=args.end_date,
        output_path=args.output,
    )
    print(f"Saved historical weather dataset to {saved}")
