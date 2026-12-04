const $ = (selector) => document.querySelector(selector);
const chatStream = $("#chat-stream");

function escapeHTML(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

function showChatError(message) {
  const banner = $("#chat-error");
  banner.textContent = message;
  banner.hidden = false;
}

function clearChatError() {
  $("#chat-error").hidden = true;
}

function addChat(role, text, citations = []) {
  const row = document.createElement("article");
  row.className = `chat-row ${role === "user" ? "user-row" : "bot-row"}`;

  const avatar = document.createElement("div");
  avatar.className = "bot-avatar";
  avatar.textContent = role === "user" ? "YOU" : "✺";

  const bubble = document.createElement("div");
  bubble.className = "chat-bubble";

  const label = document.createElement("div");
  label.className = "bubble-label";
  label.textContent =
    role === "user"
      ? "YOUR QUESTION"
      : "IP-SAKTI SAHAYAK · SOURCE-GROUNDED RESPONSE";

  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  bubble.append(label, paragraph);

  if (citations.length) {
    const wrap = document.createElement("div");
    wrap.className = "retrieved-cards-wrap";

    const heading = document.createElement("div");
    heading.className = "retrieved-cards-title";
    heading.textContent = `RETRIEVED SOURCE CARDS (${citations.length})`;

    const grid = document.createElement("div");
    grid.className = "retrieved-cards";

    const seen = new Set();
    citations.forEach((item) => {
      const key = `${item.source}|${item.page}|${(item.text || "").slice(0, 60)}`;
      if (seen.has(key)) return;
      seen.add(key);

      const card = document.createElement("article");
      card.className = `evidence-card ${item.is_demo ? "demo" : ""}`;

      const pageLabel =
        item.page !== null && item.page !== undefined ? `Page ${item.page}` : "Page N/A";
      const badgeLabel = item.is_demo ? "SAMPLE PRACTICE DATA" : "USER-UPLOADED PDF";
      const distanceLabel =
        typeof item.distance === "number" ? `Cosine dist: ${item.distance.toFixed(3)}` : "";

      card.innerHTML = `
        <div class="evidence-head">
          <span class="evidence-source">${escapeHTML(item.source || "Unknown document")} · ${escapeHTML(pageLabel)}</span>
          <div class="evidence-meta">
            ${distanceLabel ? `<span class="evidence-score">${escapeHTML(distanceLabel)}</span>` : ""}
            <span class="evidence-tag">${escapeHTML(badgeLabel)}</span>
          </div>
        </div>
        <p class="evidence-text">${escapeHTML(item.text || "")}</p>
      `;
      grid.append(card);
    });

    wrap.append(heading, grid);
    bubble.append(wrap);
  }

  row.append(avatar, bubble);
  chatStream.append(row);
  chatStream.scrollTop = chatStream.scrollHeight;
  return row;
}

function addLoadingRow() {
  const row = document.createElement("article");
  row.className = "chat-row bot-row";
  row.innerHTML = `
    <div class="bot-avatar">✺</div>
    <div class="chat-bubble">
      <div class="bubble-label">IP-SAKTI SAHAYAK · SEARCHING INDEX</div>
      <div class="loading-bubble"><span class="spinner"></span><span>Embedding query &amp; retrieving top ChromaDB chunks…</span></div>
    </div>
  `;
  chatStream.append(row);
  chatStream.scrollTop = chatStream.scrollHeight;
  return row;
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    const data = await response.json();
    if (!response.ok) throw new Error("Health check failed");
    $("#health-dot").classList.remove("offline");
    $("#health-label").textContent = "INDEX ONLINE";
    $("#kb-llm-mode").textContent = data.groq_enabled
      ? "Groq + RAG"
      : "Retrieval-Only Fallback";
    const modelName = String(data.embedding_model || "all-MiniLM-L6-v2").split("/").pop();
    $("#kb-embed-model").textContent = modelName;
  } catch {
    $("#health-dot").classList.add("offline");
    $("#health-label").textContent = "BACKEND OFFLINE";
    $("#kb-llm-mode").textContent = "Offline";
  }
}

async function loadSources() {
  try {
    const response = await fetch("/api/sources");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Unable to list sources.");
    const sources = data.sources || [];
    const totalChunks = sources.reduce((sum, item) => sum + (Number(item.chunks) || 0), 0);
    $("#source-count").textContent = String(sources.length).padStart(2, "0");
    $("#kb-sources-total").textContent = `${sources.length} document${sources.length === 1 ? "" : "s"}`;
    $("#kb-chunks-total").textContent = `${totalChunks} chunk${totalChunks === 1 ? "" : "s"}`;

    $("#source-list").innerHTML = sources.length
      ? sources
          .map(
            (source) => `
          <div class="source-item">
            <span class="source-file-icon">▤</span>
            <div>
              <strong>${escapeHTML(source.source)}</strong>
              <small>${source.chunks} indexed chunk${source.chunks === 1 ? "" : "s"}</small>
            </div>
            <span class="source-badge ${source.is_demo ? "" : "uploaded"}">${
              source.is_demo ? "SAMPLE DATA" : "UPLOADED PDF"
            }</span>
          </div>`
          )
          .join("")
      : '<div class="source-loading">No indexed sources yet.</div>';
  } catch (error) {
    $("#source-list").textContent = error.message;
  }
}

async function submitQuestion(question) {
  const text = question.trim();
  if (!text) return;
  if (text.length < 3) {
    showChatError("Please enter at least 3 characters for your research question.");
    return;
  }

  clearChatError();
  addChat("user", text);
  $("#question").value = "";
  const askButton = $("#ask-button");
  askButton.disabled = true;
  $("#mode-pill").textContent = "RETRIEVING SOURCES";
  const loadingRow = addLoadingRow();

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text }),
    });
    const payload = await response.json();
    loadingRow.remove();
    if (!response.ok) throw new Error(payload.detail || "The retrieval service could not answer.");
    addChat("assistant", payload.answer || "No response was generated.", payload.citations || []);
    $("#mode-pill").textContent =
      payload.mode === "groq-rag-tool-calling" ? "GROQ + RAG" : "RETRIEVAL ONLY";
  } catch (error) {
    loadingRow.remove();
    showChatError(error.message || "Unable to reach the IP-SAKTI backend.");
    addChat(
      "assistant",
      `${error.message} Check that the FastAPI server is running and the RAG dependencies are installed.`
    );
    $("#mode-pill").textContent = "SERVICE UNAVAILABLE";
  } finally {
    askButton.disabled = false;
  }
}

function updateSelectedFilePreview(file) {
  if (!file) {
    $("#drop-title").textContent = "Drop a PDF here or click to browse";
    $("#drop-subtitle").textContent = "Maximum 15 MB · selectable text PDFs only";
    return;
  }
  const sizeMB = (file.size / (1024 * 1024)).toFixed(2);
  $("#drop-title").textContent = file.name;
  $("#drop-subtitle").textContent = `${sizeMB} MB · Ready to extract and index`;
}

const dropZone = $("#drop-zone");
const fileInput = $("#pdf-file");

fileInput.addEventListener("change", () => {
  updateSelectedFilePreview(fileInput.files[0]);
});

["dragenter", "dragover"].forEach((evt) => {
  dropZone.addEventListener(evt, (event) => {
    event.preventDefault();
    dropZone.classList.add("is-dragging");
  });
});

["dragleave", "drop"].forEach((evt) => {
  dropZone.addEventListener(evt, (event) => {
    event.preventDefault();
    dropZone.classList.remove("is-dragging");
  });
});

dropZone.addEventListener("drop", (event) => {
  const files = event.dataTransfer?.files;
  if (files && files.length) {
    fileInput.files = files;
    updateSelectedFilePreview(files[0]);
  }
});

$("#chat-form").addEventListener("submit", (event) => {
  event.preventDefault();
  submitQuestion($("#question").value);
});

$("#question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("#chat-form").requestSubmit();
  }
});

document.querySelectorAll("[data-question]").forEach((button) =>
  button.addEventListener("click", () => submitQuestion(button.dataset.question))
);

$("#upload-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const statusEl = $("#upload-status");
  statusEl.classList.remove("is-error");
  const file = fileInput.files[0];
  if (!file) {
    statusEl.classList.add("is-error");
    statusEl.textContent = "Choose a text-based PDF file first.";
    return;
  }

  const button = $("#upload-button");
  button.disabled = true;
  button.textContent = "Extracting & indexing…";
  statusEl.textContent =
    "Reading PDF pages and generating MiniLM embeddings. The first run may download the model.";

  try {
    const form = new FormData();
    form.append("file", file);
    const response = await fetch("/api/documents/upload", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Upload failed.");
    statusEl.textContent = `Indexed ${payload.filename}: ${payload.pages} pages, ${payload.chunks_indexed} chunks. Verify source reliability before use.`;
    fileInput.value = "";
    updateSelectedFilePreview(null);
    await loadSources();
  } catch (error) {
    statusEl.classList.add("is-error");
    statusEl.textContent = error.message;
  } finally {
    button.disabled = false;
    button.innerHTML = "Index selected document <span>↗</span>";
  }
});

loadHealth();
loadSources();
