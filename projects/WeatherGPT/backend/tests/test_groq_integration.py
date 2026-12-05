"""Optional live Groq integration tests. Skipped in CI unless RUN_LIVE_GROQ_TESTS=1."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env", override=True)

RUN_LIVE = os.getenv("RUN_LIVE_GROQ_TESTS", "").strip() == "1" and bool(os.getenv("GROQ_API_KEY", "").strip())


@pytest.mark.skipif(not RUN_LIVE, reason="Optional live Groq test; set RUN_LIVE_GROQ_TESTS=1 and GROQ_API_KEY to run.")
def test_live_groq_weather_tool_calling():
    from app.assistant import ask_weather
    from app.weather_service import get_weather

    res = ask_weather("What is the weather in Hyderabad right now?", "Delhi", get_weather)
    assert res["mode"] == "groq-tool-calling"
    assert "get_weather" in res["tool_calls"]
    assert "Hyderabad" in res["resolved_city"]
    assert res["grounding_validation"]["valid"] is True
