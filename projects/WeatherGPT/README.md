# WeatherGPT — AI-Powered Weather Intelligence & Early-Warning Assistant

**Smart India Hackathon 2026 · Problem Statement 26068 · Team TRINETRA**  
**Status:** Working local full-stack application with live Open-Meteo data, interactive forecast visualizations, heuristic conditions-to-watch signals, and optional Groq tool calling.

---

## 1. Project Overview

WeatherGPT is a full-stack AI weather intelligence assistant that retrieves live meteorological forecasts for any city or region and explains them in plain, decision-oriented language. Instead of relying on fabricated or static weather dictionaries, every measurement shown in the dashboard and passed to the LLM comes directly from the live Open-Meteo Geocoding and Forecast APIs.

---

## 2. Problem Statement

Conventional weather apps dump raw numbers (temperature, humidity, wind, precipitation probability) without contextual guidance for outdoor planning, heat stress, or sudden rainfall. Conversely, standalone LLM chatbots hallucinate weather measurements when disconnected from real-time data. WeatherGPT bridges this gap by grounding an optional Groq tool-calling assistant strictly on live Open-Meteo API responses while transparently distinguishing simple forecast-derived heuristics from official meteorological warnings.

---

## 3. Key Features

- **Live City Search & Geocoding:** Resolves cities, states, and regions to coordinates and timezones via the Open-Meteo Geocoding API, plus one-click preset city chips.
- **Current Conditions Dashboard:** Displays live temperature, feels-like temperature, humidity, wind speed and compass direction, cloud cover, precipitation, sunrise/sunset, and coordinates.
- **24-Hour Outlook & Interactive SVG Visualization:** Plots a 24-hour temperature curve alongside hourly rain-probability bars and a scrollable 12-hour breakdown strip.
- **Five-Day Forecast Cards:** Shows daily conditions, high/low temperatures with comparative thermal-range bars, maximum precipitation probability, and peak wind speed.
- **Forecast-Derived Heads-Up Signals:** Computes transparent rule-based alerts (thunderstorm codes, heavy precipitation, high apparent temperature, strong wind, high 48h rain probability) clearly labeled as heuristics rather than official IMD warnings.
- **Groq LLM Tool-Calling Assistant:** Uses Groq function calling (`get_weather`) so the model must fetch live weather before answering user questions.
- **Zero-Key Fallback Mode:** Continues operating cleanly with deterministic live-data summaries when `GROQ_API_KEY` is not configured.
- **Clean Error Handling & API Docs:** Returns structured HTTP error responses (`404`, `422`, `502`), interactive loading states, and OpenAPI docs at `/docs`.

---

## 4. Technology Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2, Requests, `python-dotenv`
- **LLM Integration:** Groq Python SDK (optional tool-calling over `openai/gpt-oss-20b` or configured model)
- **Weather Data Provider:** Open-Meteo Geocoding API & Forecast API (CC BY 4.0)
- **Frontend:** Vanilla HTML5, CSS3 (responsive CSS Grid/Flexbox, custom properties), JavaScript (ES6+), inline SVG charting
- **Testing & Packaging:** Pytest, FastAPI `TestClient`, Dockerfile

---

## 5. System Architecture

```mermaid
flowchart TD
    UI[Browser Dashboard & Chat UI] -->|GET /api/weather| API[FastAPI Backend]
    UI -->|POST /api/chat| API
    API --> GEO[Open-Meteo Geocoding API]
    API --> FC[Open-Meteo Forecast API]
    API --> AGENT[Optional Groq Tool-Calling Agent]
    AGENT -->|tool_call: get_weather| GEO
    AGENT -->|tool_call: get_weather| FC
    FC --> NORM[Normalize Current, Hourly & 5-Day Data]
    NORM --> HEUR[Compute Forecast-Derived Heuristic Signals]
    NORM --> AGENT
    HEUR --> UI
    AGENT -->|Grounded Answer or Live-Data Fallback| UI
```

---

## 6. Folder Structure

```text
projects/WeatherGPT/
├── .gitignore
├── Dockerfile
├── README.md
├── backend/
│   ├── .env.example
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── assistant.py       # Optional Groq tool-calling & live-data fallback
│   │   ├── main.py            # FastAPI app, routes, CORS, static frontend mount
│   │   └── weather_service.py # Open-Meteo geocoding, forecast & heuristic signals
│   └── tests/
│       ├── __init__.py
│       └── test_weather_service.py
└── frontend/
    ├── app.js                 # Live fetch, SVG hourly chart, 5-day cards, chat UI
    ├── index.html             # Responsive weather intelligence dashboard
    └── styles.css             # Dark-slate & lime theme with mobile breakpoints
```

---

## 7. Installation Instructions

Python 3.10 or newer is recommended.

```bash
cd projects/WeatherGPT/backend
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 8. Environment Variables

Copy `backend/.env.example` to `backend/.env` for local configuration (never commit `.env` or real API keys):

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Optional Groq API key for LLM explanations | *(unset — uses live-data fallback)* |
| `GROQ_MODEL` | Groq chat model ID | `openai/gpt-oss-20b` |
| `CORS_ORIGINS` | Comma-separated allowed browser origins | `http://127.0.0.1:8000,http://localhost:8000` |

---

## 9. How to Run the Backend

From `projects/WeatherGPT/backend`:

```bash
uvicorn app.main:app --reload --port 8000
```

Interactive Swagger/OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

---

## 10. How to Run the Frontend

The FastAPI server mounts `frontend/` at `/assets` and serves `frontend/index.html` at the root URL (`/`). Once the backend is running on port `8000`, open:

```text
http://127.0.0.1:8000/
```

---

## 11. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health check, weather provider name, and `groq_enabled` flag |
| `GET` | `/api/weather?city=Hyderabad` | Geocodes the city and returns live current, 24h hourly, 5-day daily, and heuristic signals |
| `POST` | `/api/chat` | Accepts `{"message": "...", "city": "..."}` and returns a Groq tool-called or fallback answer |
| `GET` | `/` | Serves the WeatherGPT web dashboard |

---

## 12. Testing Instructions

From `projects/WeatherGPT/backend`:

```bash
pip install pytest httpx
pytest -v
```

The test suite verifies WMO weather code descriptions, daily/hourly forecast normalization, forecast-derived heuristic thresholds, FastAPI health and frontend routes, mocked live-provider responses, error handling (`404`/`422`), and the no-Groq fallback path.

---

## 13. Limitations

- **Forecasts vs. Official Warnings:** Forecast-derived "Conditions to watch" are rule-based heuristics from Open-Meteo data, not official IMD warnings, Doppler radar feeds, or emergency alerts.
- **Geocoding Disambiguation:** Searches select the top Open-Meteo geocoding match automatically; include a state or country for ambiguous city names.
- **Network Dependency:** Live weather lookups require outbound internet access to `geocoding-api.open-meteo.com` and `api.open-meteo.com`.
- **Groq Key Requirement:** Natural-language synthesis via Groq requires a user-supplied `GROQ_API_KEY`; without it, WeatherGPT provides a deterministic live-data summary.
- **Local Demo Scope:** Designed for local/portfolio demonstration; public multi-user deployment would require rate limiting and authentication.

---

## 14. Screenshots

When running locally at `http://127.0.0.1:8000/`:

- **Weather Dashboard (Left Column):** City search bar with quick presets, current conditions summary card (temperature, feels-like, humidity, wind direction, cloud cover, precipitation, sunrise/sunset), 24-hour SVG temperature & rain-probability visualization, hourly outlook strip, five-day forecast cards with thermal range bars, and heuristic "Conditions to watch" cards.
- **AI Weather Assistant (Right Column):** Persistent chat panel with backend mode indicator (`GROQ AI` or `FALLBACK`), quick-question prompt chips, and live-data grounded answers.
