from __future__ import annotations

from pathlib import Path
import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env", override=True)
import requests

from .weather_service import get_weather
from .assistant import ask_weather

BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / "frontend"
app = FastAPI(
    title="WeatherGPT API",
    version="1.0.0",
    description="Live weather intelligence using Open-Meteo with optional Groq tool calling.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=1200)
    city: str = Field(default="Hyderabad", min_length=2, max_length=100)

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "WeatherGPT",
        "weather_provider": "Open-Meteo",
        "groq_enabled": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "groq_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
    }

@app.get("/api/weather")
def weather(city: str = Query(default="Hyderabad", min_length=2, max_length=100)):
    try:
        return get_weather(city)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="The weather provider could not be reached. Please retry shortly.") from exc

@app.post("/api/chat")
def chat(payload: ChatRequest):
    try:
        return ask_weather(payload.message, payload.city, get_weather)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Live weather data is temporarily unavailable.") from exc

if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def frontend():
        return FileResponse(FRONTEND_DIR / "index.html")
