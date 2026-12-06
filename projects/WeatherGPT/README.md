# WeatherGPT — AI-Powered Weather Intelligence & Early-Warning Assistant

[![CI — WeatherGPT](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/workflows/ci-weathergpt.yml/badge.svg?branch=main)](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/workflows/ci-weathergpt.yml)

**Smart India Hackathon 2026 · Problem Statement 26068**  
**Status:** Local full-stack weather intelligence application with Open-Meteo live forecasts, TTL caching, exponential-backoff retries, in-memory rate limiting, post-generation numeric grounding validation, and an optional historical rainfall ML experiment. *(Not a publicly hosted production service or official IMD warning system.)*

---

## 1. Project Overview

WeatherGPT retrieves live meteorological data from Open-Meteo for any searched city and pairs an interactive weather dashboard (current conditions, 24-hour SVG temperature/rain curve, 5-day thermal-range cards, and heuristic heads-up signals) with a Groq tool-calling assistant. To prevent hallucinated measurements, every LLM response is validated post-generation against the exact Open-Meteo payload before reaching the user. A separate `ml/` module benchmarks causal short-term 6-hour rainfall prediction on historical Open-Meteo Archive data.

---

## 2. Problem Statement

Weather dashboards often present raw metrics without decision context, while standalone LLMs fabricate temperatures, wind speeds, and dates when disconnected from live APIs. Furthermore, naive API wrappers fail under transient upstream timeouts, suffer from UI-vs-chat city mismatches, and lack quantitative ML experimentation. WeatherGPT solves these with reliable caching/retries, strict city precedence, post-generation numeric grounding verification, and a leak-free historical ML benchmark.

---

## 3. What I Personally Implemented

- **Reliable Open-Meteo Client (`backend/app/weather_service.py`):** Added normalized city keys, thread-safe TTL caches (`GEOCODING_CACHE_TTL_SECONDS=86400`, `WEATHER_CACHE_TTL_SECONDS=300`) with explicit `cached_at`/`cache_expires_at` metadata, and exponential-backoff retries respecting `Retry-After` on transient errors (`429`, `5xx`, timeouts) while avoiding retries on permanent `4xx` errors.
- **In-Memory Rate Limiter (`backend/app/rate_limit.py`):** Implemented a configurable single-process sliding-window rate limiter (`60 req / 60s` default) returning HTTP `429` with `Retry-After`.
- **City-Selection Precedence & Numeric Grounding Validator (`backend/app/assistant.py` & `grounding.py`):** Added `resolve_requested_city()` so a city named in the user's question overrides the selected UI city, and implemented `validate_weather_grounding()` to reject fabricated temperatures, wind speeds, percentages, precipitation amounts, unit mismatches (`°F`/`mph`), or out-of-payload dates and safely fall back to the deterministic Open-Meteo summary.
- **Responsive Dashboard & SVG Visualizations (`frontend/`):** Built a 24-hour SVG temperature/precipitation curve, hourly outlook strip, 5-day cards with comparative thermal-range bars, and live `/api/health` mode indicators.
- **Historical Rainfall ML Experiment (`ml/`):** Built a standalone, leak-free pipeline (`collect_data.py`, `preprocess.py`, `features.py`, `train.py`, `evaluate.py`, `predict.py`) comparing Persistence, Logistic Regression, and HistGradientBoosting on 3 years of Hyderabad hourly archive data (`2023–2025`).

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    UI[Weather Dashboard & Chat UI] -->|GET /api/weather| RL[In-Memory Rate Limiter]
    UI -->|POST /api/chat| RL
    RL --> CACHE{TTL Cache Valid?}
    CACHE -->|Miss / Expired| RETRY[Open-Meteo Client + Exponential Backoff]
    RETRY --> GEO[Open-Meteo Geocoding & Forecast]
    CACHE -->|Hit + Explicit Expiry Meta| NORM[Normalize Current, 24h & 5-Day Data]
    GEO --> NORM
    UI -->|Chat Message + Selected City| PREC[City Precedence Resolver]
    PREC --> AGENT[Groq Tool-Calling Agent]
    AGENT -->|get_weather| NORM
    AGENT --> VALID[Post-Generation Numeric & Date Validator]
    VALID -->|All Numbers/Dates Verified| UI
    VALID -->|Unsupported Claim Detected| FALLBACK[Deterministic Live-Data Fallback]
    FALLBACK --> UI
```

---

## 5. Actual Folder Structure

```text
projects/WeatherGPT/
├── .gitignore
├── Dockerfile
├── README.md
├── docs/
│   └── screenshots/
│       └── weathergpt-dashboard.png
├── backend/
│   ├── .env.example
│   ├── .env.production.example
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── assistant.py        # City precedence, Groq tool calling & safe fallback
│   │   ├── grounding.py        # Post-generation numeric & date grounding validator
│   │   ├── main.py             # FastAPI routes, rate limiter & CORS
│   │   ├── rate_limit.py       # Single-process in-memory sliding-window limiter
│   │   └── weather_service.py  # TTL cache, retries, Open-Meteo normalization
│   └── tests/
│       ├── __init__.py
│       ├── test_groq_integration.py
│       ├── test_reliability_and_ml.py
│       └── test_weather_service.py
├── frontend/
│   ├── app.js
│   ├── index.html
│   └── styles.css
└── ml/
    ├── README.md
    ├── collect_data.py
    ├── evaluate.py
    ├── features.py
    ├── predict.py
    ├── preprocess.py
    ├── requirements.txt
    ├── train.py
    └── reports/
        ├── experiment_report.json
        └── experiment_report.md
```

---

## 6. Real Application Screenshot

![WeatherGPT Live Dashboard, 24h Chart, 5-Day Cards, and Groq Tool-Calling Chat](docs/screenshots/weathergpt-dashboard.png)

*Live local capture showing Hyderabad current conditions, hourly temperature curve & strip, 5-day forecast cards with thermal-range bars, heuristic disclaimer, and a verified `GROQ TOOL CALL` chat response.*

---

## 7. Tech Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2, Requests, `python-dotenv`
- **LLM Integration:** Groq Python SDK (`openai/gpt-oss-20b`) with required `get_weather` tool call + fallback
- **Weather Data:** Open-Meteo Geocoding, Forecast, and Historical Archive APIs (CC BY 4.0)
- **ML Experiment:** `scikit-learn` (`LogisticRegression`, `HistGradientBoostingClassifier`), `pandas`, `numpy`, `joblib`
- **Frontend:** Vanilla HTML5, CSS3, ES6 JavaScript, inline SVG charting
- **Testing & CI:** Pytest, FastAPI `TestClient`, GitHub Actions (`ci-weathergpt.yml`)

---

## 8. Setup Instructions

```bash
cd projects/WeatherGPT/backend
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Start the FastAPI backend & frontend from `projects/WeatherGPT/backend`:

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://127.0.0.1:8000/` (Swagger docs at `http://127.0.0.1:8000/docs`).

### Deployment Preparation (Docker, CORS & Rate-Limiting Scope)

- **CORS:** Configured via `CORS_ORIGINS`; update `backend/.env.production.example` to your exact frontend origin(s) before deploying.
- **Rate Limiting Scope:** `InMemoryRateLimiter` protects a **single worker process** in memory; multi-worker or horizontal deployments should enforce limits at Redis or an API gateway.
- **Docker Build & Run:**
  ```bash
  docker build -t weathergpt ./projects/WeatherGPT
  docker run --rm -p 8000:8000 -e GROQ_API_KEY="$GROQ_API_KEY" weathergpt
  ```

---

## 9. Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Optional Groq API key (loaded from `backend/.env` with `override=True`) | *(unset — live-data fallback)* |
| `GROQ_MODEL` | Groq model ID | `openai/gpt-oss-20b` |
| `GEOCODING_CACHE_TTL_SECONDS` | TTL for cached city geocoding lookups | `86400` |
| `WEATHER_CACHE_TTL_SECONDS` | Short TTL for weather forecast cache | `300` |
| `OPEN_METEO_CONNECT_TIMEOUT` | Upstream connect timeout (seconds) | `5` |
| `OPEN_METEO_READ_TIMEOUT` | Upstream read timeout (seconds) | `15` |
| `OPEN_METEO_MAX_RETRIES` | Retries on transient `429`/`5xx`/timeouts | `2` |
| `RATE_LIMIT_ENABLED` | Enable single-process rate limiter | `true` |
| `RATE_LIMIT_REQUESTS` | Max requests per window per client IP | `60` |
| `RATE_LIMIT_WINDOW_SECONDS` | Sliding window size (seconds) | `60` |
| `CORS_ORIGINS` | Comma-separated permitted origins | `http://127.0.0.1:8000,http://localhost:8000` |

---

## 10. API Documentation

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, Groq status, rate-limiter scope, and cache TTL settings |
| `GET` | `/api/weather?city=Hyderabad` | Geocodes city and returns live/cached Open-Meteo current, 24h, 5-day, and heuristic signals |
| `POST` | `/api/chat` | Resolves city precedence, executes Groq `get_weather` tool call, validates numeric grounding |

---

## 11. Unit Test Instructions

Offline unit tests require no internet access or Groq API key:

```bash
cd projects/WeatherGPT/backend
pip install -r ../ml/requirements.txt pytest httpx
pytest -v
```

Latest verified offline suite outcome: **28 passed, 0 failed**; the optional live-provider test file was excluded to guarantee no cloud calls. Covers TTL cache expiry, exponential backoff + `Retry-After`, invalid payloads/timeouts, rate-limit `429`, city-selection precedence, numeric/date/unit grounding validation, mocked Groq hallucination rejection, ML causal features, chronological split anti-leakage, and multi-seed temporal-bootstrap helpers.

---

## 12. Integration Test Instructions

To run the optional live Groq + Open-Meteo integration test using your local `backend/.env`:

```bash
# Windows PowerShell
$env:RUN_LIVE_GROQ_TESTS = "1"
pytest tests/test_groq_integration.py -v
```

Latest verified live run: **`test_live_groq_weather_tool_calling PASSED` (1 passed)** with `mode="groq-tool-calling"`, city precedence overriding `"Delhi"` to `"Hyderabad"`, and `grounding_validation["valid"] == True`.

---

## 13. ML Experiment Results (Short-Term 6-Hour Rainfall Prediction)

Evaluated on real **Open-Meteo Historical Weather Archive** hourly observations for Hyderabad (`2023-01-01` to `2025-12-31`), using strictly causal lag/rolling features and a **chronological 70% / 15% / 15% split with a 6-hour embargo gap** (`18,392` train / `3,935` val / `3,936` test rows; test period `2025-07-20` to `2025-12-31`, positive rate `0.3450`). Full details: [`ml/README.md`](ml/README.md) and [`ml/reports/experiment_report.md`](ml/reports/experiment_report.md).

| Model | Val-Tuned Threshold | Precision | Recall | F1 | PR-AUC | Brier Score | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Persistence Baseline (`precip_roll_6h > 0.1 mm`) | 0.150 | 0.6974 | 0.7010 | 0.6992 | 0.5921 | 0.1620 | 0.0391 |
| Logistic Regression | 0.350 | 0.7067 | 0.8748 | 0.7818 | 0.8588 | 0.1105 | 0.0552 |
| HistGradientBoostingClassifier | 0.300 | 0.7089 | 0.8932 | 0.7905 | 0.8720 | 0.1002 | 0.0257 |

A separate **sequence-aligned** comparison uses the 3,913 examples for which both the 24-hour LSTM windows and tabular baselines have valid inputs. On this same held-out set, HistGradientBoosting scored F1 `0.7901`, ROC-AUC `0.9339`, PR-AUC `0.8730`, Brier `0.0993`, and ECE `0.0259`; the PyTorch LSTM scored F1 `0.7982`, ROC-AUC `0.9362`, PR-AUC `0.8739`, Brier `0.1184`, and ECE `0.1705`. A separate five-seed study found mean F1 `0.7928 ± 0.0045` for HistGradientBoosting and `0.7966 ± 0.0066` for LSTM; their temporal block-bootstrap F1 intervals overlap. This pilot does not establish a clear winner or cross-year reliability. Raw probabilities from the LSTM remain less calibrated; this is an offline experiment and does not drive live forecasts. See [`ml/README.md`](ml/README.md) and [the detailed multi-seed report](ml/reports/multiseed_robustness.md).

**Evaluation limitation:** This chronological test period was reused in earlier baseline and multi-seed experiments. These results are not from a fresh independent holdout and do not establish generalization to other locations or future years.

---

## 14. Design Decisions and Trade-offs

- **Post-generation numeric validation over blind trust:** Regex extraction catches fabricated numbers (`°C`, `°F`, `km/h`, `mph`, `mm`, `%`) and invalid forecast dates, falling back to Open-Meteo summaries rather than displaying ungrounded numbers. Trade-off: spelled-out numbers (e.g., `"thirty degrees"`) or complex arithmetic derivations are outside regex scope.
- **Keeping the ML model decoupled from live forecasting:** The single-station historical model beats the persistence baseline (`0.8720` vs `0.5921` PR-AUC, `0.1002` vs `0.1620` Brier), but lacks upper-air dynamics and radar. Therefore, Open-Meteo's operational NWP forecast remains the sole source for live user forecasts.

---

## 15. Known Limitations

- **Heuristics vs. Official Warnings:** "Conditions to watch" are simple forecast-derived rules, not official IMD warnings or emergency alerts.
- **Numeric Validator Scope:** Does not parse spelled-out numbers or multi-field derived arithmetic.
- **Single-City ML Scope:** Trained solely on Hyderabad ERA5-derived archive data (`2023–2025`) and requires retraining for other geographies.
- **In-Memory Caching & Rate Limiting:** Reset on process restart and scoped to a single FastAPI worker.

---

## 16. Future Scope

- Expand the ML experiment to multi-city datasets and seasonal cross-validation.
- Integrate official IMD / CAP alert feeds where publicly available.
- Support Redis-backed shared caching and rate limiting for multi-replica cloud deployments.
