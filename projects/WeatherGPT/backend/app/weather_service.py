"""Live weather retrieval from Open-Meteo. No fabricated weather values."""
from __future__ import annotations

from typing import Any
import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = (5, 15)

WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle",
    53: "Moderate drizzle", 55: "Dense drizzle", 56: "Freezing drizzle",
    57: "Dense freezing drizzle", 61: "Slight rain", 63: "Moderate rain",
    65: "Heavy rain", 66: "Freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow",
    77: "Snow grains", 80: "Slight rain showers", 81: "Moderate rain showers",
    82: "Violent rain showers", 85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


def weather_description(code: int | float | None) -> str:
    if code is None:
        return "Conditions unavailable"
    try:
        return WEATHER_CODES.get(int(code), "Unknown conditions")
    except (TypeError, ValueError):
        return "Unknown conditions"


def resolve_location(city: str, session: requests.Session | None = None) -> dict[str, Any]:
    city = (city or "").strip()
    if not city or len(city) > 100:
        raise ValueError("Enter a valid city or place name (up to 100 characters).")
    client = session or requests.Session()
    response = client.get(
        GEOCODING_URL,
        params={"name": city, "count": 5, "language": "en", "format": "json"},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    matches = response.json().get("results") or []
    if not matches:
        raise LookupError(f"No matching location was found for '{city}'. Try adding the state or country.")
    # The first result is a convenience default; the returned full place label is shown to users.
    place = matches[0]
    return {
        "name": place.get("name", city),
        "admin1": place.get("admin1"),
        "country": place.get("country"),
        "latitude": float(place["latitude"]),
        "longitude": float(place["longitude"]),
        "timezone": place.get("timezone", "auto"),
    }


def _daily_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    daily = payload.get("daily") or {}
    dates = daily.get("time") or []
    rows: list[dict[str, Any]] = []
    for index, date in enumerate(dates):
        def at(key: str) -> Any:
            values = daily.get(key) or []
            return values[index] if index < len(values) else None
        code = at("weather_code")
        rows.append({
            "date": date,
            "weather_code": code,
            "condition": weather_description(code),
            "temp_max_c": at("temperature_2m_max"),
            "temp_min_c": at("temperature_2m_min"),
            "precipitation_probability_max": at("precipitation_probability_max"),
            "wind_speed_max_kmh": at("wind_speed_10m_max"),
            "sunrise": at("sunrise"),
            "sunset": at("sunset"),
        })
    return rows


def build_conditions_to_watch(current: dict[str, Any], daily: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Transparent demo heuristics, not official meteorological warnings."""
    signals: list[dict[str, str]] = []
    code = current.get("weather_code")
    apparent = current.get("feels_like_c")
    wind = current.get("wind_speed_kmh")
    if code in {95, 96, 99}:
        signals.append({"level": "heads-up", "title": "Thunderstorm conditions", "detail": "The current forecast reports thunderstorm conditions. Check official local guidance before outdoor activities."})
    elif code in {65, 67, 82, 86}:
        signals.append({"level": "heads-up", "title": "Heavy precipitation conditions", "detail": "The current forecast reports heavy precipitation. Allow extra travel time and check official local guidance."})
    if isinstance(apparent, (int, float)) and apparent >= 40:
        signals.append({"level": "caution", "title": "High apparent temperature", "detail": f"Feels-like temperature is {apparent:.0f}°C. Consider heat exposure and hydration."})
    if isinstance(wind, (int, float)) and wind >= 45:
        signals.append({"level": "caution", "title": "Strong wind in the current forecast", "detail": f"Forecast wind speed is {wind:.0f} km/h. Be cautious around exposed areas."})
    if daily and any((row.get("precipitation_probability_max") or 0) >= 70 for row in daily[:2]):
        signals.append({"level": "info", "title": "High rain probability in the next two days", "detail": "At least one of the next two daily forecasts has a precipitation probability of 70% or higher."})
    if not signals:
        signals.append({"level": "info", "title": "No configured weather heads-up detected", "detail": "This is not confirmation of safe conditions and does not replace official weather warnings."})
    return signals


def get_weather(city: str, session: requests.Session | None = None) -> dict[str, Any]:
    client = session or requests.Session()
    location = resolve_location(city, client)
    response = client.get(
        FORECAST_URL,
        params={
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,rain,showers,weather_code,cloud_cover,wind_speed_10m,wind_direction_10m",
            "hourly": "temperature_2m,precipitation_probability,weather_code",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max,sunrise,sunset",
            "forecast_days": 5,
            "timezone": "auto",
        },
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    current_raw = payload.get("current") or {}
    current = {
        "time": current_raw.get("time"),
        "temperature_c": current_raw.get("temperature_2m"),
        "feels_like_c": current_raw.get("apparent_temperature"),
        "humidity_percent": current_raw.get("relative_humidity_2m"),
        "is_day": bool(current_raw.get("is_day", 0)),
        "precipitation_mm": current_raw.get("precipitation"),
        "rain_mm": current_raw.get("rain"),
        "showers_mm": current_raw.get("showers"),
        "weather_code": current_raw.get("weather_code"),
        "condition": weather_description(current_raw.get("weather_code")),
        "cloud_cover_percent": current_raw.get("cloud_cover"),
        "wind_speed_kmh": current_raw.get("wind_speed_10m"),
        "wind_direction_degrees": current_raw.get("wind_direction_10m"),
    }
    daily = _daily_rows(payload)
    hourly_raw = payload.get("hourly") or {}
    times = hourly_raw.get("time") or []
    temps = hourly_raw.get("temperature_2m") or []
    rain_probs = hourly_raw.get("precipitation_probability") or []
    codes = hourly_raw.get("weather_code") or []
    hourly = []
    for i, time_value in enumerate(times[:24]):
        hourly.append({
            "time": time_value,
            "temperature_c": temps[i] if i < len(temps) else None,
            "precipitation_probability": rain_probs[i] if i < len(rain_probs) else None,
            "condition": weather_description(codes[i] if i < len(codes) else None),
        })
    place_label = ", ".join(filter(None, [location["name"], location["admin1"], location["country"]]))
    return {
        "location": {**location, "label": place_label},
        "timezone": payload.get("timezone", location["timezone"]),
        "current": current,
        "hourly": hourly,
        "daily": daily,
        "conditions_to_watch": build_conditions_to_watch(current, daily),
        "source": "Open-Meteo",
        "source_url": "https://open-meteo.com/",
        "retrieved_at": current.get("time"),
        "warning_scope": "Forecast-derived demo heuristics only. Not official IMD warnings or emergency alerts.",
    }
