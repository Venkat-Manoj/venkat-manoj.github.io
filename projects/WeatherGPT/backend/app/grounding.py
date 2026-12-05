"""Post-generation numeric and date grounding validator for WeatherGPT responses.

Limitations: Uses structured regex matching for numeric weather values with units and
calendar dates. It does not parse spelled-out numbers (e.g., "thirty degrees") or
arbitrary multi-step arithmetic derived from multiple forecast fields.
"""
from __future__ import annotations

from datetime import datetime
import re
from typing import Any

TEMP_C_RE = re.compile(r"(?<!\w)(-?\d+(?:\.\d+)?)\s*(?:°\s*C|℃|\bdegrees?\s+celsius\b)", re.IGNORECASE)
TEMP_F_RE = re.compile(r"(?<!\w)(-?\d+(?:\.\d+)?)\s*(?:°\s*F|℉|\bdegrees?\s+fahrenheit\b)", re.IGNORECASE)
TEMP_DEG_RE = re.compile(r"(?<!\w)(-?\d+(?:\.\d+)?)\s*°(?!\s*[FC]\b)")
WIND_KMH_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)\s*km/h\b", re.IGNORECASE)
WIND_MPH_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)\s*mph\b", re.IGNORECASE)
PRECIP_MM_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)\s*mm\b", re.IGNORECASE)
PERCENT_RE = re.compile(r"(?<!\w)(\d+(?:\.\d+)?)\s*%")
ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
MONTH_DAY_RE = re.compile(
    r"\b(\d{1,2})\s+(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(\d{4})\b",
    re.IGNORECASE,
)


def _collect_allowed_values(weather: dict[str, Any]) -> dict[str, Any]:
    current = weather.get("current") or {}
    hourly = weather.get("hourly") or []
    daily = weather.get("daily") or []

    temps_c: list[float] = []
    percents: list[float] = []
    winds_kmh: list[float] = []
    precips_mm: list[float] = []
    dates: set[str] = set()

    for key in ("temperature_c", "feels_like_c"):
        if isinstance(current.get(key), (int, float)):
            temps_c.append(float(current[key]))
    for key in ("humidity_percent", "cloud_cover_percent"):
        if isinstance(current.get(key), (int, float)):
            percents.append(float(current[key]))
    if isinstance(current.get("wind_speed_kmh"), (int, float)):
        winds_kmh.append(float(current["wind_speed_kmh"]))
    for key in ("precipitation_mm", "rain_mm", "showers_mm"):
        if isinstance(current.get(key), (int, float)):
            precips_mm.append(float(current[key]))
    if isinstance(current.get("time"), str) and len(current["time"]) >= 10:
        dates.add(current["time"][:10])

    for h in hourly:
        if isinstance(h.get("temperature_c"), (int, float)):
            temps_c.append(float(h["temperature_c"]))
        if isinstance(h.get("precipitation_probability"), (int, float)):
            percents.append(float(h["precipitation_probability"]))
        if isinstance(h.get("time"), str) and len(h["time"]) >= 10:
            dates.add(h["time"][:10])

    for d in daily:
        for key in ("temp_max_c", "temp_min_c"):
            if isinstance(d.get(key), (int, float)):
                temps_c.append(float(d[key]))
        if isinstance(d.get("precipitation_probability_max"), (int, float)):
            percents.append(float(d["precipitation_probability_max"]))
        if isinstance(d.get("wind_speed_max_kmh"), (int, float)):
            winds_kmh.append(float(d["wind_speed_max_kmh"]))
        if isinstance(d.get("date"), str) and len(d["date"]) >= 10:
            dates.add(d["date"][:10])

    # Include hourly/daily temperature range bounds? Only exact points (+ rounding tolerance) are allowed,
    # plus heuristic threshold constants explicitly embedded in conditions_to_watch (e.g. 40°C, 45 km/h, 70%).
    return {
        "temps_c": temps_c,
        "percents": percents,
        "winds_kmh": winds_kmh,
        "precips_mm": precips_mm,
        "dates": dates,
    }


def _matches_any(value: float, allowed: list[float], tolerance: float) -> bool:
    return any(abs(value - ref) <= tolerance for ref in allowed)


def validate_weather_grounding(answer: str, weather: dict[str, Any]) -> dict[str, Any]:
    """Verify numeric weather claims and dates in `answer` against `weather`."""
    text = (answer or "").strip()
    if not text:
        return {"valid": False, "violations": ["empty_answer"]}

    allowed = _collect_allowed_values(weather)
    violations: list[str] = []

    for match in TEMP_C_RE.findall(text) + TEMP_DEG_RE.findall(text):
        val = float(match)
        if not _matches_any(val, allowed["temps_c"], 0.6):
            violations.append(f"unsupported_temp_c:{val}")

    for match in TEMP_F_RE.findall(text):
        val_f = float(match)
        allowed_f = [(c * 9.0 / 5.0) + 32.0 for c in allowed["temps_c"]]
        if not _matches_any(val_f, allowed_f, 1.2):
            violations.append(f"unsupported_temp_f:{val_f}")

    for match in WIND_KMH_RE.findall(text):
        val = float(match)
        if not _matches_any(val, allowed["winds_kmh"], 0.6):
            violations.append(f"unsupported_wind_kmh:{val}")

    for match in WIND_MPH_RE.findall(text):
        val_mph = float(match)
        allowed_mph = [w * 0.621371 for w in allowed["winds_kmh"]]
        if not _matches_any(val_mph, allowed_mph, 0.8):
            violations.append(f"unsupported_wind_mph:{val_mph}")

    for match in PRECIP_MM_RE.findall(text):
        val = float(match)
        if not _matches_any(val, allowed["precips_mm"], 0.25):
            violations.append(f"unsupported_precip_mm:{val}")

    for match in PERCENT_RE.findall(text):
        val = float(match)
        if not _matches_any(val, allowed["percents"], 1.0):
            violations.append(f"unsupported_percent:{val}")

    for iso_date in ISO_DATE_RE.findall(text):
        if allowed["dates"] and iso_date not in allowed["dates"]:
            violations.append(f"unsupported_date:{iso_date}")

    for day, mon, year in MONTH_DAY_RE.findall(text):
        for fmt in ("%d %b %Y", "%d %B %Y"):
            try:
                parsed = datetime.strptime(f"{day} {mon} {year}", fmt).strftime("%Y-%m-%d")
                if allowed["dates"] and parsed not in allowed["dates"]:
                    violations.append(f"unsupported_date:{parsed}")
                break
            except ValueError:
                continue

    return {"valid": len(violations) == 0, "violations": violations}
