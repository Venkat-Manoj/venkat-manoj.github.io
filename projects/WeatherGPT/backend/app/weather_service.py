"""Live weather retrieval from Open-Meteo with TTL caching and exponential-backoff retries."""
from __future__ import annotations

from datetime import datetime, timezone
import os
import re
import threading
import time
from typing import Any
import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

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


class TTLCache:
    """Thread-safe in-memory TTL cache with explicit expiration metadata."""

    def __init__(self, ttl_seconds: int) -> None:
        self.ttl_seconds = max(0, int(ttl_seconds))
        self._store: dict[str, tuple[float, float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: str, *, now: float | None = None) -> tuple[Any | None, dict[str, Any] | None]:
        if self.ttl_seconds <= 0:
            return None, None
        mono_now = time.monotonic() if now is None else float(now)
        with self._lock:
            entry = self._store.get(key)
            if not entry:
                return None, None
            expires_mono, cached_epoch, value = entry
            if mono_now >= expires_mono:
                del self._store[key]
                return None, None
            remaining = max(0.0, expires_mono - mono_now)
            return value, {
                "cache_hit": True,
                "cached_at": datetime.fromtimestamp(cached_epoch, timezone.utc).isoformat(),
                "cache_expires_at": datetime.fromtimestamp(cached_epoch + self.ttl_seconds, timezone.utc).isoformat(),
                "cache_ttl_seconds": self.ttl_seconds,
                "cache_remaining_seconds": round(remaining, 1),
            }

    def set(self, key: str, value: Any, *, now: float | None = None) -> dict[str, Any]:
        mono_now = time.monotonic() if now is None else float(now)
        epoch_now = time.time()
        meta = {
            "cache_hit": False,
            "cached_at": datetime.fromtimestamp(epoch_now, timezone.utc).isoformat(),
            "cache_expires_at": datetime.fromtimestamp(epoch_now + self.ttl_seconds, timezone.utc).isoformat(),
            "cache_ttl_seconds": self.ttl_seconds,
        }
        if self.ttl_seconds <= 0:
            return meta
        with self._lock:
            self._store[key] = (mono_now + self.ttl_seconds, epoch_now, value)
        return meta

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_GEOCODE_CACHE = TTLCache(int(os.getenv("GEOCODING_CACHE_TTL_SECONDS", "86400")))
_WEATHER_CACHE = TTLCache(int(os.getenv("WEATHER_CACHE_TTL_SECONDS", "300")))


def clear_caches() -> None:
    _GEOCODE_CACHE.clear()
    _WEATHER_CACHE.clear()


def normalize_city_key(city: str) -> str:
    return re.sub(r"\s+", " ", (city or "").strip().lower())


def _get_timeouts() -> tuple[float, float]:
    connect = float(os.getenv("OPEN_METEO_CONNECT_TIMEOUT", "5"))
    read = float(os.getenv("OPEN_METEO_READ_TIMEOUT", "15"))
    return (max(0.5, connect), max(1.0, read))


def _request_with_retries(
    client: requests.Session | Any,
    url: str,
    params: dict[str, Any],
    *,
    max_retries: int | None = None,
    base_backoff: float = 0.4,
    sleep_fn=time.sleep,
) -> Any:
    """Execute GET with exponential backoff and Retry-After handling for transient errors only."""
    retries = int(os.getenv("OPEN_METEO_MAX_RETRIES", "2")) if max_retries is None else max(0, int(max_retries))
    timeout = _get_timeouts()
    last_exc: Exception | None = None

    for attempt in range(retries + 1):
        try:
            response = client.get(url, params=params, timeout=timeout)
            status = getattr(response, "status_code", 200)
            if status in RETRYABLE_STATUS_CODES and attempt < retries:
                headers = getattr(response, "headers", {}) or {}
                retry_after_raw = headers.get("Retry-After")
                delay = base_backoff * (2 ** attempt)
                if retry_after_raw is not None:
                    try:
                        delay = min(10.0, max(0.0, float(retry_after_raw)))
                    except (TypeError, ValueError):
                        pass
                sleep_fn(delay)
                continue
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status not in RETRYABLE_STATUS_CODES or attempt >= retries:
                raise
            last_exc = exc
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_exc = exc
            if attempt >= retries:
                raise
        except requests.RequestException:
            raise
        sleep_fn(base_backoff * (2 ** attempt))

    if last_exc:
        raise last_exc
    raise requests.RequestException("Open-Meteo request failed.")


def weather_description(code: int | float | None) -> str:
    if code is None:
        return "Conditions unavailable"
    try:
        return WEATHER_CODES.get(int(code), "Unknown conditions")
    except (TypeError, ValueError):
        return "Unknown conditions"


def resolve_location(
    city: str,
    session: requests.Session | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    city = (city or "").strip()
    if not city or len(city) > 100:
        raise ValueError("Enter a valid city or place name (up to 100 characters).")
    key = normalize_city_key(city)
    if use_cache and session is None:
        cached, _ = _GEOCODE_CACHE.get(key)
        if cached is not None:
            return dict(cached)

    client = session or requests.Session()
    response = _request_with_retries(
        client,
        GEOCODING_URL,
        params={"name": city, "count": 5, "language": "en", "format": "json"},
    )
    matches = response.json().get("results") or []
    if not matches:
        raise LookupError(f"No matching location was found for '{city}'. Try adding the state or country.")
    place = matches[0]
    resolved = {
        "name": place.get("name", city),
        "admin1": place.get("admin1"),
        "country": place.get("country"),
        "latitude": float(place["latitude"]),
        "longitude": float(place["longitude"]),
        "timezone": place.get("timezone", "auto"),
    }
    if use_cache and session is None:
        _GEOCODE_CACHE.set(key, resolved)
    return resolved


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


def get_weather(
    city: str,
    session: requests.Session | None = None,
    *,
    use_cache: bool = True,
) -> dict[str, Any]:
    key = normalize_city_key(city)
    if use_cache and session is None:
        cached, cache_meta = _WEATHER_CACHE.get(key)
        if cached is not None and cache_meta is not None:
            return {**cached, "cache": cache_meta, "is_live_fetch": False}

    client = session or requests.Session()
    location = resolve_location(city, session=client if session is not None else None, use_cache=use_cache)
    response = _request_with_retries(
        client,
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
    )
    payload = response.json()
    if not isinstance(payload, dict) or "current" not in payload:
        raise ValueError("Received an invalid weather payload from Open-Meteo.")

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
    result = {
        "location": {**location, "label": place_label},
        "timezone": payload.get("timezone", location["timezone"]),
        "current": current,
        "hourly": hourly,
        "daily": daily,
        "conditions_to_watch": build_conditions_to_watch(current, daily),
        "source": "Open-Meteo",
        "source_url": "https://open-meteo.com/",
        "retrieved_at": current.get("time"),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "warning_scope": "Forecast-derived demo heuristics only. Not official IMD warnings or emergency alerts.",
    }
    if use_cache and session is None:
        cache_meta = _WEATHER_CACHE.set(key, result)
        return {**result, "cache": cache_meta, "is_live_fetch": True}
    return {**result, "cache": {"cache_hit": False, "cache_ttl_seconds": 0}, "is_live_fetch": True}
