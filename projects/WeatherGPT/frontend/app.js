const $ = (selector) => document.querySelector(selector);
let selectedCity = "Hyderabad";
let latestWeather = null;

function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

const iconFor = (condition = "") => {
  const value = String(condition).toLowerCase();
  if (value.includes("thunder")) return "ϟ";
  if (value.includes("rain") || value.includes("drizzle") || value.includes("shower")) return "☂";
  if (value.includes("snow")) return "❄";
  if (value.includes("fog")) return "≋";
  if (value.includes("cloud") || value.includes("overcast")) return "☁";
  return "☀";
};

const dayLabel = (date) =>
  new Date(`${date}T12:00:00`).toLocaleDateString(undefined, { weekday: "short" });

const shortHour = (isoTime = "") => {
  const part = String(isoTime).split("T")[1] || isoTime;
  return part.slice(0, 5);
};

const compassDirection = (deg) => {
  if (deg === null || deg === undefined || Number.isNaN(Number(deg))) return "";
  const dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
  return dirs[Math.round(((Number(deg) % 360) / 45)) % 8];
};

const safe = (value, suffix = "") =>
  value === null || value === undefined ? "—" : `${value}${suffix}`;

function showError(message) {
  const banner = $("#error-banner");
  banner.textContent = message;
  banner.hidden = false;
}

function clearError() {
  $("#error-banner").hidden = true;
}

function updateActiveCityChip(cityName) {
  document.querySelectorAll(".city-chip").forEach((chip) => {
    chip.classList.toggle(
      "active",
      chip.dataset.city.toLowerCase() === String(cityName || "").toLowerCase()
    );
  });
}

function renderHourlyVisualization(hourly = []) {
  const chartWrap = $("#hourly-chart-wrap");
  const strip = $("#hourly-strip");

  const valid = hourly.filter((item) => typeof item.temperature_c === "number");
  if (!valid.length) {
    chartWrap.innerHTML = '<div class="forecast-placeholder">Hourly forecast data unavailable.</div>';
    strip.innerHTML = "";
    return;
  }

  const temps = valid.map((h) => h.temperature_c);
  const minT = Math.min(...temps);
  const maxT = Math.max(...temps);
  const span = Math.max(maxT - minT, 2);

  const width = 680;
  const height = 140;
  const padX = 24;
  const padTop = 22;
  const padBottom = 26;
  const plotW = width - padX * 2;
  const plotH = height - padTop - padBottom;

  const points = valid.map((h, i) => {
    const x = padX + (valid.length === 1 ? plotW / 2 : (i / (valid.length - 1)) * plotW);
    const yTemp = padTop + (1 - (h.temperature_c - minT) / span) * plotH;
    const rain = Math.max(0, Math.min(100, Number(h.precipitation_probability ?? 0)));
    const barH = (rain / 100) * (plotH * 0.55);
    return { x, yTemp, rain, barH, item: h, i };
  });

  const linePath = points
    .map((p, idx) => `${idx === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.yTemp.toFixed(1)}`)
    .join(" ");
  const areaPath = `${linePath} L ${points[points.length - 1].x.toFixed(1)} ${(height - padBottom).toFixed(1)} L ${points[0].x.toFixed(1)} ${(height - padBottom).toFixed(1)} Z`;

  const bars = points
    .map((p) => {
      if (p.barH <= 0.5) return "";
      const barW = Math.max(6, Math.min(14, plotW / valid.length - 4));
      return `<rect x="${(p.x - barW / 2).toFixed(1)}" y="${(height - padBottom - p.barH).toFixed(1)}" width="${barW.toFixed(1)}" height="${p.barH.toFixed(1)}" rx="3" fill="rgba(122, 214, 208, 0.28)" />`;
    })
    .join("");

  const labels = points
    .filter((p) => p.i % 4 === 0 || p.i === points.length - 1)
    .map(
      (p) => `
      <circle cx="${p.x.toFixed(1)}" cy="${p.yTemp.toFixed(1)}" r="3.5" fill="#c8f36a" />
      <text x="${p.x.toFixed(1)}" y="${(p.yTemp - 8).toFixed(1)}" text-anchor="middle" fill="#f2f5fa" font-size="10" font-weight="700">${Math.round(p.item.temperature_c)}°</text>
      <text x="${p.x.toFixed(1)}" y="${height - 6}" text-anchor="middle" fill="#8495ac" font-size="9">${escapeHTML(shortHour(p.item.time))}</text>`
    )
    .join("");

  chartWrap.innerHTML = `
    <div class="chart-legend">
      <span>24h range: <strong>${minT.toFixed(1)}°C</strong> to <strong>${maxT.toFixed(1)}°C</strong></span>
      <div class="chart-legend-items">
        <span><span class="legend-dot legend-temp"></span>Temperature (°C)</span>
        <span><span class="legend-dot legend-rain"></span>Rain probability (%)</span>
      </div>
    </div>
    <svg class="hourly-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="24-hour temperature and rain probability chart">
      <defs>
        <linearGradient id="tempFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(200, 243, 106, 0.26)" />
          <stop offset="100%" stop-color="rgba(200, 243, 106, 0.0)" />
        </linearGradient>
      </defs>
      <line x1="${padX}" y1="${height - padBottom}" x2="${width - padX}" y2="${height - padBottom}" stroke="rgba(190,210,239,0.14)" />
      ${bars}
      <path d="${areaPath}" fill="url(#tempFill)" />
      <path d="${linePath}" fill="none" stroke="#c8f36a" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" />
      ${labels}
    </svg>`;

  strip.innerHTML = valid
    .slice(0, 12)
    .map(
      (h) => `
      <article class="hourly-item">
        <div class="hourly-time">${escapeHTML(shortHour(h.time))}</div>
        <div class="hourly-icon" aria-hidden="true">${iconFor(h.condition)}</div>
        <div class="hourly-temp">${safe(h.temperature_c, "°")}</div>
        <div class="hourly-rain">◌ ${safe(h.precipitation_probability, "%")}</div>
      </article>`
    )
    .join("");
}

function renderWeather(data) {
  latestWeather = data;
  selectedCity = data.location.name;
  $("#city-input").value = data.location.name;
  updateActiveCityChip(data.location.name);

  $("#location-name").textContent = data.location.label;
  $("#weather-time").textContent = `Updated ${data.current.time || "just now"} · ${data.timezone || "local time"}`;
  $("#current-icon").textContent = iconFor(data.current.condition);
  $("#current-temp").textContent = safe(data.current.temperature_c, "°");
  $("#current-condition").textContent = data.current.condition;
  $("#feels-like").textContent = safe(data.current.feels_like_c, "°");
  $("#humidity").textContent = safe(data.current.humidity_percent, "%");

  const dir = compassDirection(data.current.wind_direction_degrees);
  $("#wind").textContent = `${safe(data.current.wind_speed_kmh, " km/h")}${dir ? ` ${dir}` : ""}`;
  $("#cloud-cover").textContent = safe(data.current.cloud_cover_percent, "%");
  $("#precipitation").textContent = safe(data.current.precipitation_mm, " mm");

  const today = (data.daily || [])[0] || {};
  const sunrise = today.sunrise ? shortHour(today.sunrise) : "—";
  const sunset = today.sunset ? shortHour(today.sunset) : "—";
  $("#sun-times").textContent = `${sunrise} / ${sunset}`;

  $("#coordinates").textContent = `${data.location.latitude.toFixed(2)}°, ${data.location.longitude.toFixed(2)}°`;
  $("#current-card").classList.remove("loading-card");

  renderHourlyVisualization(data.hourly || []);

  const daily = data.daily || [];
  const allMins = daily.map((d) => d.temp_min_c).filter((v) => typeof v === "number");
  const allMaxs = daily.map((d) => d.temp_max_c).filter((v) => typeof v === "number");
  const globalMin = allMins.length ? Math.min(...allMins) : 0;
  const globalMax = allMaxs.length ? Math.max(...allMaxs) : 40;
  const globalSpan = Math.max(globalMax - globalMin, 1);

  $("#forecast-grid").innerHTML = daily
    .map((day, index) => {
      const low = typeof day.temp_min_c === "number" ? day.temp_min_c : globalMin;
      const high = typeof day.temp_max_c === "number" ? day.temp_max_c : globalMax;
      const leftPct = Math.max(0, ((low - globalMin) / globalSpan) * 100);
      const widthPct = Math.max(12, ((high - low) / globalSpan) * 100);
      return `
      <article class="forecast-day">
        <div class="day-name">${index === 0 ? "TODAY" : escapeHTML(dayLabel(day.date).toUpperCase())}</div>
        <div class="day-icon" aria-hidden="true">${iconFor(day.condition)}</div>
        <div class="day-condition">${escapeHTML(day.condition)}</div>
        <div class="day-high">${safe(day.temp_max_c, "°")}</div>
        <div class="temp-bar-track" aria-hidden="true">
          <div class="temp-bar-fill" style="left:${leftPct.toFixed(1)}%;width:${Math.min(100 - leftPct, widthPct).toFixed(1)}%"></div>
        </div>
        <div class="day-low">${safe(day.temp_min_c, "°")}</div>
        <div class="rain-prob">◌ ${safe(day.precipitation_probability_max, "%")}</div>
        <div class="day-wind">Wind ${safe(day.wind_speed_max_kmh, " km/h")}</div>
      </article>`;
    })
    .join("");

  $("#signals-list").innerHTML = (data.conditions_to_watch || [])
    .map(
      (signal) => `
      <article class="signal ${escapeHTML(signal.level)}">
        <span class="signal-mark"></span>
        <div>
          <strong>${escapeHTML(signal.title)}</strong>
          <p>${escapeHTML(signal.detail)}</p>
        </div>
      </article>`
    )
    .join("");
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) throw new Error("Health check failed");
    const data = await response.json();
    $("#llm-provider-status").textContent = data.groq_enabled
      ? "Groq tool-calling + Open-Meteo"
      : "Live-data fallback mode (no Groq key)";
    $("#assist-tag").textContent = data.groq_enabled ? "GROQ AI" : "FALLBACK";
    $("#service-dot").classList.remove("error");
    $("#service-status-label").textContent = "LIVE FORECAST";
  } catch {
    $("#llm-provider-status").textContent = "Backend unreachable";
    $("#service-dot").classList.add("error");
    $("#service-status-label").textContent = "API OFFLINE";
  }
}

async function loadWeather(city) {
  clearError();
  const btn = $("#search-btn");
  btn.disabled = true;
  btn.textContent = "Loading…";
  $("#current-card").classList.add("loading-card");
  $("#location-name").textContent = "Finding location…";
  $("#forecast-grid").innerHTML = '<div class="forecast-placeholder">Retrieving current conditions and five-day outlook…</div>';
  $("#hourly-chart-wrap").innerHTML = '<div class="forecast-placeholder">Loading 24-hour curve…</div>';
  $("#hourly-strip").innerHTML = "";

  try {
    const response = await fetch(`/api/weather?city=${encodeURIComponent(city)}`);
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Unable to retrieve the forecast.");
    renderWeather(payload);
  } catch (error) {
    $("#current-card").classList.remove("loading-card");
    $("#location-name").textContent = "Location unavailable";
    showError(error.message || "Unable to connect to the WeatherGPT API. Start the FastAPI server and retry.");
  } finally {
    btn.disabled = false;
    btn.innerHTML = "Explore <span>↗</span>";
  }
}

function addMessage(role, content) {
  const messages = $("#chat-messages");
  const node = document.createElement("div");
  node.className = `message ${role === "user" ? "user-message" : "assistant-message"}`;
  const avatar = document.createElement("div");
  avatar.className = "message-avatar";
  avatar.textContent = role === "user" ? "You" : "✳";
  const contentBox = document.createElement("div");
  contentBox.className = "message-content";
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "YOU" : "WEATHERGPT";
  const paragraph = document.createElement("p");
  paragraph.textContent = content;
  contentBox.append(label, paragraph);
  node.append(avatar, contentBox);
  messages.append(node);
  messages.scrollTop = messages.scrollHeight;
}

async function sendMessage(message) {
  const text = message.trim();
  if (!text) return;
  addMessage("user", text);
  $("#chat-input").value = "";
  const submitBtn = $("#chat-submit");
  submitBtn.disabled = true;
  $("#assistant-mode").textContent = "FETCHING LIVE DATA…";

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, city: selectedCity }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "The assistant could not complete this request.");
    if (payload.weather) renderWeather(payload.weather);
    addMessage("assistant", payload.answer || "The forecast was retrieved, but no explanation was returned.");
    $("#assistant-mode").textContent = payload.mode === "groq-tool-calling" ? "GROQ TOOL CALL" : "LIVE DATA FALLBACK";
  } catch (error) {
    addMessage("assistant", `${error.message} Check that the backend is running and try again.`);
    $("#assistant-mode").textContent = "RETRY NEEDED";
  } finally {
    submitBtn.disabled = false;
  }
}

$("#search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const city = $("#city-input").value.trim();
  if (city.length < 2) {
    showError("Please enter at least 2 characters for a city or place name.");
    return;
  }
  loadWeather(city);
});

document.querySelectorAll(".city-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("#city-input").value = chip.dataset.city;
    loadWeather(chip.dataset.city);
  });
});

$("#chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage($("#chat-input").value);
});

$("#chat-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("#chat-form").requestSubmit();
  }
});

document.querySelectorAll(".suggestion").forEach((button) =>
  button.addEventListener("click", () => sendMessage(button.dataset.prompt))
);

loadHealth();
loadWeather(selectedCity);
