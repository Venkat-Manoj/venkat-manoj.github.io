from fastapi.testclient import TestClient

from app.main import app
from app.weather_service import weather_description, build_conditions_to_watch, _daily_rows


def test_weather_code_description():
    assert weather_description(0) == "Clear sky"
    assert weather_description(95) == "Thunderstorm"
    assert weather_description(999) == "Unknown conditions"


def test_daily_rows_keeps_units_and_dates():
    payload = {"daily": {
        "time": ["2026-12-04"], "weather_code": [61],
        "temperature_2m_max": [31], "temperature_2m_min": [22],
        "precipitation_probability_max": [75], "wind_speed_10m_max": [20],
        "sunrise": ["2026-12-04T06:30"], "sunset": ["2026-12-04T17:40"],
    }}
    rows = _daily_rows(payload)
    assert rows[0]["date"] == "2026-12-04"
    assert rows[0]["condition"] == "Slight rain"
    assert rows[0]["temp_max_c"] == 31


def test_signals_are_explicitly_forecast_derived():
    current = {"weather_code": 95, "feels_like_c": 41, "wind_speed_kmh": 50}
    signals = build_conditions_to_watch(current, [])
    titles = {item["title"] for item in signals}
    assert "Thunderstorm conditions" in titles
    assert "High apparent temperature" in titles
    assert "Strong wind in the current forecast" in titles


def test_get_weather_uses_live_provider_payload_not_static_dictionary():
    from app.weather_service import get_weather, GEOCODING_URL, FORECAST_URL

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload
        def raise_for_status(self):
            return None
        def json(self):
            return self._payload

    class FakeSession:
        def get(self, url, params, timeout):
            if url == GEOCODING_URL:
                return FakeResponse({"results": [{"name": "Hyderabad", "admin1": "Telangana", "country": "India", "latitude": 17.385, "longitude": 78.4867, "timezone": "Asia/Kolkata"}]})
            assert url == FORECAST_URL
            return FakeResponse({
                "timezone": "Asia/Kolkata",
                "current": {"time": "2026-12-04T14:00", "temperature_2m": 29, "relative_humidity_2m": 55, "apparent_temperature": 31, "is_day": 1, "precipitation": 0, "rain": 0, "showers": 0, "weather_code": 2, "cloud_cover": 40, "wind_speed_10m": 12, "wind_direction_10m": 180},
                "hourly": {"time": ["2026-12-04T14:00", "2026-12-04T15:00"], "temperature_2m": [29, 30], "precipitation_probability": [10, 20], "weather_code": [2, 1]},
                "daily": {"time": ["2026-12-04"], "weather_code": [2], "temperature_2m_max": [31], "temperature_2m_min": [22], "precipitation_probability_max": [10], "wind_speed_10m_max": [15], "sunrise": ["2026-12-04T06:30"], "sunset": ["2026-12-04T17:40"]},
            })

    payload = get_weather("Hyderabad", session=FakeSession())
    assert payload["source"] == "Open-Meteo"
    assert payload["location"]["country"] == "India"
    assert payload["current"]["temperature_c"] == 29
    assert payload["daily"][0]["temp_max_c"] == 31
    assert len(payload["hourly"]) == 2
    assert payload["hourly"][1]["precipitation_probability"] == 20


def test_assistant_fallback_uses_weather_function_without_groq(monkeypatch):
    from app.assistant import ask_weather
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    sample = {"location": {"label": "Hyderabad"}, "current": {"condition": "Partly cloudy", "temperature_c": 29, "feels_like_c": 31, "humidity_percent": 55, "wind_speed_kmh": 12}, "daily": []}
    result = ask_weather("How is the weather?", "Hyderabad", lambda city: sample)
    assert result["mode"] == "live-data-fallback"
    assert "Hyderabad" in result["answer"]
    assert result["weather"] == sample


def test_api_health_and_frontend_served(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = TestClient(app)
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["weather_provider"] == "Open-Meteo"
    assert body["groq_enabled"] is False

    home = client.get("/")
    assert home.status_code == 200
    assert "WeatherGPT" in home.text


def test_api_weather_and_chat_with_mocked_provider(monkeypatch):
    sample = {
        "location": {"name": "Hyderabad", "admin1": "Telangana", "country": "India", "latitude": 17.385, "longitude": 78.4867, "timezone": "Asia/Kolkata", "label": "Hyderabad, Telangana, India"},
        "timezone": "Asia/Kolkata",
        "current": {"time": "2026-12-04T14:00", "temperature_c": 29, "feels_like_c": 31, "humidity_percent": 55, "is_day": True, "precipitation_mm": 0, "rain_mm": 0, "showers_mm": 0, "weather_code": 2, "condition": "Partly cloudy", "cloud_cover_percent": 40, "wind_speed_kmh": 12, "wind_direction_degrees": 180},
        "hourly": [{"time": "2026-12-04T14:00", "temperature_c": 29, "precipitation_probability": 10, "condition": "Partly cloudy"}],
        "daily": [{"date": "2026-12-04", "weather_code": 2, "condition": "Partly cloudy", "temp_max_c": 31, "temp_min_c": 22, "precipitation_probability_max": 10, "wind_speed_max_kmh": 15, "sunrise": "2026-12-04T06:30", "sunset": "2026-12-04T17:40"}],
        "conditions_to_watch": [{"level": "info", "title": "No configured weather heads-up detected", "detail": "Not official weather warnings."}],
        "source": "Open-Meteo",
        "source_url": "https://open-meteo.com/",
        "retrieved_at": "2026-12-04T14:00",
        "warning_scope": "Forecast-derived demo heuristics only.",
    }
    monkeypatch.setattr("app.main.get_weather", lambda city: sample)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = TestClient(app)

    weather_res = client.get("/api/weather", params={"city": "Hyderabad"})
    assert weather_res.status_code == 200
    assert weather_res.json()["location"]["name"] == "Hyderabad"

    chat_res = client.post("/api/chat", json={"message": "Will it rain today?", "city": "Hyderabad"})
    assert chat_res.status_code == 200
    assert chat_res.json()["mode"] == "live-data-fallback"
    assert "Hyderabad" in chat_res.json()["answer"]


def test_api_weather_handles_unknown_city_and_validation(monkeypatch):
    def raise_not_found(city: str):
        raise LookupError(f"No matching location was found for '{city}'.")

    monkeypatch.setattr("app.main.get_weather", raise_not_found)
    client = TestClient(app)
    res_404 = client.get("/api/weather", params={"city": "NonExistentCityXYZ"})
    assert res_404.status_code == 404

    res_422 = client.get("/api/weather", params={"city": "x"})
    assert res_422.status_code == 422
