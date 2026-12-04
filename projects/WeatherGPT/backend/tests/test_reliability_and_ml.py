from __future__ import annotations

import sys
from types import SimpleNamespace
import types
import numpy as np
import pandas as pd
import pytest
import requests
from fastapi.testclient import TestClient

from app.assistant import ask_weather, resolve_requested_city
from app.grounding import validate_weather_grounding
from app.main import app, rate_limiter
from app.rate_limit import InMemoryRateLimiter
from app.weather_service import (
    FORECAST_URL,
    GEOCODING_URL,
    TTLCache,
    _request_with_retries,
    clear_caches,
    get_weather,
    normalize_city_key,
)

# --- Sample weather payload fixture ---

SAMPLE_WEATHER = {
    "location": {"name": "Hyderabad", "admin1": "Telangana", "country": "India", "latitude": 17.385, "longitude": 78.4867, "timezone": "Asia/Kolkata", "label": "Hyderabad, Telangana, India"},
    "timezone": "Asia/Kolkata",
    "current": {
        "time": "2026-12-04T14:00",
        "temperature_c": 29.0,
        "feels_like_c": 31.0,
        "humidity_percent": 55,
        "is_day": True,
        "precipitation_mm": 0.0,
        "rain_mm": 0.0,
        "showers_mm": 0.0,
        "weather_code": 2,
        "condition": "Partly cloudy",
        "cloud_cover_percent": 40,
        "wind_speed_kmh": 12.0,
        "wind_direction_degrees": 180,
    },
    "hourly": [
        {"time": "2026-12-04T14:00", "temperature_c": 29.0, "precipitation_probability": 10, "condition": "Partly cloudy"},
        {"time": "2026-12-04T15:00", "temperature_c": 30.0, "precipitation_probability": 20, "condition": "Mainly clear"},
    ],
    "daily": [
        {"date": "2026-12-04", "weather_code": 2, "condition": "Partly cloudy", "temp_max_c": 31.0, "temp_min_c": 22.0, "precipitation_probability_max": 10, "wind_speed_max_kmh": 15.0, "sunrise": "2026-12-04T06:30", "sunset": "2026-12-04T17:40"},
        {"date": "2026-12-05", "weather_code": 0, "condition": "Clear sky", "temp_max_c": 32.0, "temp_min_c": 21.0, "precipitation_probability_max": 5, "wind_speed_max_kmh": 14.0, "sunrise": "2026-12-05T06:31", "sunset": "2026-12-05T17:40"},
    ],
    "conditions_to_watch": [{"level": "info", "title": "No configured weather heads-up detected", "detail": "Not official weather warnings."}],
    "source": "Open-Meteo",
    "source_url": "https://open-meteo.com/",
    "retrieved_at": "2026-12-04T14:00",
    "warning_scope": "Forecast-derived demo heuristics only.",
}


# --- TTL Cache & Retry tests ---

def test_ttl_cache_normalization_and_expiry():
    assert normalize_city_key("  New   Delhi ") == "new delhi"
    cache = TTLCache(ttl_seconds=60)
    cache.set("hyderabad", {"temp": 29}, now=100.0)
    val, meta = cache.get("hyderabad", now=120.0)
    assert val == {"temp": 29}
    assert meta["cache_hit"] is True
    assert meta["cache_remaining_seconds"] == 40.0

    expired_val, expired_meta = cache.get("hyderabad", now=160.0)
    assert expired_val is None
    assert expired_meta is None


def test_retry_strategy_retries_transient_with_retry_after_and_skips_404():
    sleeps: list[float] = []

    class Resp:
        def __init__(self, status_code, headers=None, payload=None):
            self.status_code = status_code
            self.headers = headers or {}
            self._payload = payload or {}

        def raise_for_status(self):
            if self.status_code >= 400:
                err = requests.HTTPError(f"HTTP {self.status_code}")
                err.response = self
                raise err

        def json(self):
            return self._payload

    class FlakySession:
        def __init__(self):
            self.calls = 0

        def get(self, url, params, timeout):
            self.calls += 1
            if self.calls == 1:
                return Resp(429, headers={"Retry-After": "1.5"})
            if self.calls == 2:
                raise requests.Timeout("timed out")
            return Resp(200, payload={"ok": True})

    flaky = FlakySession()
    out = _request_with_retries(flaky, FORECAST_URL, {}, max_retries=2, sleep_fn=sleeps.append)
    assert out.json() == {"ok": True}
    assert flaky.calls == 3
    assert sleeps[0] == 1.5

    class NotFoundSession:
        def __init__(self):
            self.calls = 0

        def get(self, url, params, timeout):
            self.calls += 1
            return Resp(404)

    nf = NotFoundSession()
    with pytest.raises(requests.HTTPError):
        _request_with_retries(nf, FORECAST_URL, {}, max_retries=2, sleep_fn=sleeps.append)
    assert nf.calls == 1


def test_invalid_provider_payload_and_timeout_handling():
    class BadPayloadSession:
        def get(self, url, params, timeout):
            class R:
                status_code = 200
                headers = {}
                def raise_for_status(self): return None
                def json(self):
                    if url == GEOCODING_URL:
                        return {"results": [{"name": "Hyderabad", "latitude": 17.38, "longitude": 78.48}]}
                    return {"unexpected": "schema"}
            return R()

    with pytest.raises(ValueError, match="invalid weather payload"):
        get_weather("Hyderabad", session=BadPayloadSession(), use_cache=False)

    class TimeoutSession:
        def get(self, url, params, timeout):
            raise requests.Timeout("provider timed out")

    with pytest.raises(requests.Timeout):
        _request_with_retries(TimeoutSession(), FORECAST_URL, {}, max_retries=1, sleep_fn=lambda _: None)


# --- Rate Limiter tests ---

def test_in_memory_rate_limiter_enforces_limit_and_window():
    limiter = InMemoryRateLimiter(max_requests=2, window_seconds=30, enabled=True)
    assert limiter.check("127.0.0.1", now=10.0)[0] is True
    assert limiter.check("127.0.0.1", now=15.0)[0] is True
    allowed, retry_after = limiter.check("127.0.0.1", now=20.0)
    assert allowed is False
    assert retry_after >= 1
    assert limiter.check("127.0.0.1", now=41.0)[0] is True


def test_api_rate_limit_429_response(monkeypatch):
    rate_limiter.reset()
    monkeypatch.setattr(rate_limiter, "max_requests", 1)
    monkeypatch.setattr(rate_limiter, "enabled", True)
    monkeypatch.setattr("app.main.get_weather", lambda city: SAMPLE_WEATHER)
    client = TestClient(app)

    first = client.get("/api/weather", params={"city": "Hyderabad"})
    second = client.get("/api/weather", params={"city": "Hyderabad"})
    assert first.status_code == 200
    assert second.status_code == 429
    assert "Retry-After" in second.headers
    rate_limiter.reset()
    monkeypatch.setattr(rate_limiter, "max_requests", 60)


# --- City-selection precedence tests ---

def test_city_selection_precedence_overrides_ui_when_user_names_city():
    city, src = resolve_requested_city("What is the weather in Mumbai right now?", "Hyderabad")
    assert city == "Mumbai"
    assert src == "user_message"

    city2, src2 = resolve_requested_city("Will it rain this afternoon?", "Bengaluru")
    assert city2 == "Bengaluru"
    assert src2 == "ui_selection"


def test_assistant_resolves_conflicting_city_from_user_message(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    seen_cities: list[str] = []

    def fake_fetch(city: str):
        seen_cities.append(city)
        return {**SAMPLE_WEATHER, "location": {**SAMPLE_WEATHER["location"], "label": f"{city}, India"}}

    res = ask_weather("Check rain in Chennai tomorrow", "Hyderabad", fake_fetch)
    assert seen_cities == ["Chennai"]
    assert res["resolved_city"] == "Chennai, India"
    assert res["city_resolution_source"] == "user_message"


# --- Numeric grounding validation tests ---

def test_numeric_grounding_validator_accepts_grounded_and_prose_numbers():
    valid_answer = (
        "1. In Hyderabad on 2026-12-04 (4 Dec 2026), it is 29°C (feels like 31°C) with 55% humidity, "
        "12 km/h wind, 0 mm rain, and a 5-day outlook reaching 32°C on 2026-12-05. "
        "Plan in 2-hour windows and check 3 practical tips."
    )
    out = validate_weather_grounding(valid_answer, SAMPLE_WEATHER)
    assert out["valid"] is True
    assert out["violations"] == []


def test_numeric_grounding_validator_rejects_altered_invented_units_and_dates():
    altered_temp = validate_weather_grounding("It is currently 37°C in Hyderabad.", SAMPLE_WEATHER)
    assert altered_temp["valid"] is False
    assert any("unsupported_temp_c" in v for v in altered_temp["violations"])

    invented_wind = validate_weather_grounding("Expect 85 km/h winds today.", SAMPLE_WEATHER)
    assert invented_wind["valid"] is False
    assert any("unsupported_wind_kmh" in v for v in invented_wind["violations"])

    bad_unit_f = validate_weather_grounding("Temperature is 110°F.", SAMPLE_WEATHER)
    assert bad_unit_f["valid"] is False
    assert any("unsupported_temp_f" in v for v in bad_unit_f["violations"])

    bad_date = validate_weather_grounding("Forecast for 2026-12-25 shows 29°C.", SAMPLE_WEATHER)
    assert bad_date["valid"] is False
    assert any("unsupported_date" in v for v in bad_date["violations"])


def test_assistant_falls_back_when_mocked_groq_hallucinates_numbers(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mocked")

    class HallucinatingCompletions:
        def __init__(self):
            self.turns = 0
        def create(self, **kwargs):
            self.turns += 1
            if self.turns == 1:
                call = SimpleNamespace(id="tc1", function=SimpleNamespace(name="get_weather", arguments='{"city":"Hyderabad"}'))
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hyderabad is 48°C with 95 km/h winds!", tool_calls=None))])

    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=lambda api_key: SimpleNamespace(chat=SimpleNamespace(completions=HallucinatingCompletions()))))
    res = ask_weather("How hot is it?", "Hyderabad", lambda c: SAMPLE_WEATHER)
    assert res["mode"] == "live-data-fallback"
    assert "numeric_grounding_failed" in res["fallback_reason"]
    assert "29.0°C" in res["answer"]


def test_assistant_mocked_groq_passes_when_numbers_match(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_mocked")

    class GroundedCompletions:
        def __init__(self):
            self.turns = 0
        def create(self, **kwargs):
            self.turns += 1
            if self.turns == 1:
                call = SimpleNamespace(id="tc1", function=SimpleNamespace(name="get_weather", arguments='{"city":"Hyderabad"}'))
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[call]))])
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hyderabad is 29°C with 55% humidity and 12 km/h wind on 2026-12-04.", tool_calls=None))])

    monkeypatch.setitem(sys.modules, "groq", types.SimpleNamespace(Groq=lambda api_key: SimpleNamespace(chat=SimpleNamespace(completions=GroundedCompletions()))))
    res = ask_weather("How is the weather?", "Hyderabad", lambda c: SAMPLE_WEATHER)
    assert res["mode"] == "groq-tool-calling"
    assert res["grounding_validation"]["valid"] is True


# --- ML preprocessing, temporal leakage & metrics tests ---

def test_ml_preprocessing_causal_features_and_no_leakage():
    from pathlib import Path
    ml_dir = Path(__file__).resolve().parents[2] / "ml"
    if str(ml_dir) not in sys.path:
        sys.path.insert(0, str(ml_dir))
    from evaluate import compute_classification_metrics
    from features import FEATURE_COLUMNS, build_causal_features, chronological_split
    from preprocess import preprocess_hourly

    rng = np.random.default_rng(42)
    n = 120
    raw = pd.DataFrame({
        "time": pd.date_range("2025-01-01", periods=n, freq="h").astype(str),
        "temperature_2m": 25.0 + rng.normal(0, 2, n),
        "relative_humidity_2m": 60.0 + rng.uniform(-10, 30, n),
        "dew_point_2m": 18.0 + rng.normal(0, 1, n),
        "surface_pressure": 1010.0 + rng.normal(0, 2, n),
        "cloud_cover": rng.uniform(0, 100, n),
        "wind_speed_10m": rng.uniform(2, 20, n),
        "precipitation": rng.choice([0.0, 0.0, 0.0, 0.5, 2.0], size=n),
    })
    clean, stats = preprocess_hourly(raw)
    assert stats["rows_after_cleaning"] == n - 6

    feats = build_causal_features(clean)
    assert all(col in feats.columns for col in FEATURE_COLUMNS)

    train_df, val_df, test_df = chronological_split(feats, embargo_hours=6)
    assert train_df["time"].max() < val_df["time"].min()
    assert val_df["time"].max() < test_df["time"].min()
    # Embargo gap of at least 7 hours between split boundaries.
    assert (val_df["time"].min() - train_df["time"].max()).total_seconds() >= 7 * 3600

    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.3])
    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["brier_score"] < 0.05
