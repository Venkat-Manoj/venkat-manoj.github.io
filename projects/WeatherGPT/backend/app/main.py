from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import requests

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env", override=True)

from .assistant import ask_weather
from .rate_limit import InMemoryRateLimiter
from .weather_service import get_weather

BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / "frontend"

rate_limiter = InMemoryRateLimiter(
    max_requests=int(os.getenv("RATE_LIMIT_REQUESTS", "60")),
    window_seconds=int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")),
    enabled=os.getenv("RATE_LIMIT_ENABLED", "true").strip().lower() == "true",
)

app = FastAPI(
    title="WeatherGPT API",
    version="1.1.0",
    description="Live weather intelligence using Open-Meteo with TTL caching, retries, numeric grounding, and optional Groq tool calling.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=1200)
    city: str = Field(default="Hyderabad", min_length=2, max_length=100)


def _enforce_rate_limit(request: Request) -> None:
    client_host = request.client.host if request.client else "unknown"
    allowed, retry_after = rate_limiter.check(client_host)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please wait before sending more requests.",
            headers={"Retry-After": str(retry_after)},
        )


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "WeatherGPT",
        "weather_provider": "Open-Meteo",
        "groq_enabled": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "groq_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
        "rate_limiter": {
            "scope": "in-memory-single-process",
            "enabled": rate_limiter.enabled,
            "max_requests": rate_limiter.max_requests,
            "window_seconds": rate_limiter.window_seconds,
        },
        "cache_ttl_seconds": {
            "geocoding": int(os.getenv("GEOCODING_CACHE_TTL_SECONDS", "86400")),
            "weather": int(os.getenv("WEATHER_CACHE_TTL_SECONDS", "300")),
        },
    }


@app.get("/api/weather")
def weather(request: Request, city: str = Query(default="Hyderabad", min_length=2, max_length=100)):
    _enforce_rate_limit(request)
    try:
        return get_weather(city)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="The weather provider could not be reached. Please retry shortly.") from exc


@app.post("/api/chat")
def chat(request: Request, payload: ChatRequest):
    _enforce_rate_limit(request)
    try:
        return ask_weather(payload.message, payload.city, get_weather)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Live weather data is temporarily unavailable.") from exc


if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def frontend():
        return FileResponse(FRONTEND_DIR / "index.html")
