"""Optional Groq tool-calling assistant over live Open-Meteo data."""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Callable

logger = logging.getLogger(__name__)

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Retrieve live current conditions and a five-day forecast from Open-Meteo for a named city. Use this before answering weather questions. Never fabricate measurements or official alerts.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City or place name, optionally with state/country."}},
            "required": ["city"],
        },
    },
}

SYSTEM_PROMPT = """You are WeatherGPT, a weather information assistant.
You MUST call get_weather for every question asking about weather, forecast, rain, heat, wind, or outdoor planning.
Use only the returned Open-Meteo values for weather facts. Never invent observations, forecast numbers, or official warnings.
Explain that forecast-derived heads-up signals are not official IMD warnings. Keep recommendations practical and proportionate.
If the user asks unrelated questions, politely steer them back to weather and location planning."""


def _fallback_answer(weather: dict[str, Any]) -> str:
    current = weather["current"]
    days = weather.get("daily", [])[:3]
    city = weather["location"]["label"]
    lines = [
        f"Current conditions for {city}: {current.get('condition')}, {current.get('temperature_c')}°C.",
        f"Feels like {current.get('feels_like_c')}°C, humidity {current.get('humidity_percent')}%, wind {current.get('wind_speed_kmh')} km/h.",
    ]
    if days:
        lines.append("Near-term outlook: " + "; ".join(
            f"{row['date']}: {row['condition']}, {row['temp_min_c']}–{row['temp_max_c']}°C, rain probability up to {row['precipitation_probability_max']}%"
            for row in days
        ) + ".")
    lines.append("These are forecast details, not official IMD warnings. Check local official advisories during severe weather.")
    return "\n\n".join(lines)


def _classify_groq_error(exc: Exception) -> str:
    """Return a safe, secret-free error category for diagnostics."""
    name = type(exc).__name__
    msg = str(exc).lower()
    if "AuthenticationError" in name or "401" in msg or "invalid api key" in msg or "expired_api_key" in msg:
        return "authentication_error"
    if "RateLimitError" in name or "429" in msg:
        return "rate_limit_error"
    if "NotFoundError" in name or "model" in msg and ("not found" in msg or "does not exist" in msg or "decommissioned" in msg):
        return "model_unavailable"
    if "BadRequestError" in name or "400" in msg:
        return "bad_request"
    if "Connection" in name or "Timeout" in name:
        return "network_or_connection_error"
    return "provider_error"


def ask_weather(message: str, city: str, fetch_weather: Callable[[str], dict[str, Any]]) -> dict[str, Any]:
    """Try the user's Groq tool-calling workflow; safely degrade to live-data summary."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        weather = fetch_weather(city)
        return {"answer": _fallback_answer(weather), "weather": weather, "mode": "live-data-fallback", "fallback_reason": "groq_not_configured"}

    try:
        from groq import Groq
        client = Groq(api_key=api_key)
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Selected location: {city}. User question: {message}"},
        ]
        first = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=[WEATHER_TOOL],
            tool_choice="required",
            temperature=0.2,
            max_completion_tokens=900,
        )
        assistant_message = first.choices[0].message
        tool_calls = assistant_message.tool_calls or []
        if not tool_calls:
            weather = fetch_weather(city)
            return {"answer": _fallback_answer(weather), "weather": weather, "mode": "live-data-fallback", "fallback_reason": "no_tool_call_returned"}

        tool_message = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in tool_calls
            ],
        }
        if assistant_message.content:
            tool_message["content"] = assistant_message.content
        messages.append(tool_message)
        primary_weather: dict[str, Any] | None = None
        for call in tool_calls:
            if call.function.name != "get_weather":
                raise ValueError("The model requested an unsupported tool.")
            arguments = json.loads(call.function.arguments or "{}")
            requested_city = str(arguments.get("city") or city).strip()[:100]
            result = fetch_weather(requested_city)
            primary_weather = primary_weather or result
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "name": "get_weather",
                "content": json.dumps(result),
            })
        second = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=900,
        )
        answer = second.choices[0].message.content or _fallback_answer(primary_weather)
        return {"answer": answer, "weather": primary_weather, "mode": "groq-tool-calling", "model": model, "tool_calls": [c.function.name for c in tool_calls]}
    except Exception as exc:
        reason = _classify_groq_error(exc)
        logger.warning("WeatherGPT Groq call fell back to live-data summary (%s: %s)", reason, type(exc).__name__)
        # Weather display must continue working when the LLM/provider is unavailable.
        weather = fetch_weather(city)
        return {"answer": _fallback_answer(weather), "weather": weather, "mode": "live-data-fallback", "fallback_reason": reason}
