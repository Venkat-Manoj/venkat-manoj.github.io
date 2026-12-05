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

function addChat(role, text, citations = [], metaInfo = null) {
  const row = document.createElement("article");
  row.className = `chat-row ${role === "user" ? "user-row" : "bot-row"}`;

  const avatar = document.createElement("div");
  avatar.className = "bot-avatar";
  avatar.textContent = role === "user" ? "YOU" : "✺";

  const bubble = document.createElement("div");
  bubble.className = "chat-bubble";

  const label = document.createElement("div");
  label.className = "bubble-label";
  const verificationBadge = metaInfo?.verified ? " · CITATIONS VERIFIED" : "";
  label.textContent =
    role === "user"
      ? "YOUR QUESTION"
      : `IP-SAKTI SAHAYAK · SOURCE-GROUNDED RESPONSE${verificationBadge}`;

  const paragraph = document.createElement("p");
  paragraph.style.whiteSpace = "pre-line";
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

      const eidPrefix = item.evidence_id ? `[${item.evidence_id}] ` : "";
      const pageLabel =
        item.page !== null && item.page !== undefined ? `Page ${item.page}` : "Page N/A";
      const badgeLabel = item.is_demo
        ? "SAMPLE PRACTICE DATA"
        : item.source_type === "official-government-pdf"
          ? "OFFICIAL STATUTE"
          : "USER-UPLOADED PDF";
      // ChromaDB cosine distance is a distance metric (lower = closer), never displayed as confidence %.
      const distanceLabel =
        typeof item.distance === "number" ? `Cosine dist: ${item.distance.toFixed(3)}` : "";

      card.innerHTML = `
        <div class="evidence-head">
          <span class="evidence-source">${escapeHTML(eidPrefix)}${escapeHTML(item.source || "Unknown document")} · ${escapeHTML(pageLabel)}</span>
          <div class="evidence-meta">
            ${distanceLabel ? `<span class="evidence-score" title="ChromaDB cosine distance (lower is closer; not a confidence percentage)">${escapeHTML(distanceLabel)}</span>` : ""}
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
      <div class="loading-bubble"><span class="spinner"></span><span>Running hybrid retrieval &amp; relevance check…</span></div>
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
      ? `Groq + ${(data.retrieval_mode || "hybrid").toUpperCase()}`
      : "Retrieval-Only Fallback";
    const modelName = String(data.embedding_model || "all-MiniLM-L6-v2").split("/").pop();
    $("#kb-embed-model").textContent = modelName;
  } catch {
    $("#health-dot").classList.add("offline");
    $("#health-label").textContent = "BACKEND OFFLINE";
    $("#kb-llm-mode").textContent = "Offline";
  }
}

async function deleteDocument(docId, sourceName) {
  const statusEl = $("#upload-status");
  statusEl.classList.remove("is-error");
  try {
    const response = await fetch(`/api/sources/${encodeURIComponent(docId)}`, { method: "DELETE" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Delete failed.");
    statusEl.textContent = `Deleted "${sourceName}" (${payload.deleted_chunks} chunks removed).`;
    await loadSources();
  } catch (error) {
    statusEl.classList.add("is-error");
    statusEl.textContent = error.message;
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
              <small>${source.chunks} chunk${source.chunks === 1 ? "" : "s"}${source.doc_id ? ` · ${escapeHTML(source.doc_id)}` : ""}</small>
            </div>
            <div class="source-actions">
              <span class="source-badge ${source.is_demo ? "" : "uploaded"}">${
                source.is_demo
                  ? "SAMPLE DATA"
                  : source.source_type === "official-government-pdf"
                    ? "OFFICIAL STATUTE"
                    : "UPLOADED PDF"
              }</span>
              ${
                !source.is_demo && source.doc_id
                  ? `<button type="button" class="source-delete-btn" data-doc-id="${escapeHTML(source.doc_id)}" data-source-name="${escapeHTML(source.source)}">Delete</button>`
                  : ""
              }
            </div>
          </div>`
          )
          .join("")
      : '<div class="source-loading">No indexed sources yet.</div>';

    document.querySelectorAll(".source-delete-btn").forEach((btn) => {
      btn.addEventListener("click", () => deleteDocument(btn.dataset.docId, btn.dataset.sourceName));
    });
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

    const verified = Boolean(payload.citation_verification?.valid);
    addChat("assistant", payload.answer || "No response was generated.", payload.citations || [], { verified });

    if (payload.mode === "groq-rag-tool-calling") {
      $("#mode-pill").textContent = "GROQ + RAG";
    } else if (payload.mode === "insufficient-evidence") {
      $("#mode-pill").textContent = "INSUFFICIENT EVIDENCE";
    } else {
      $("#mode-pill").textContent = "RETRIEVAL ONLY";
    }
  } catch (error) {
    loadingRow.remove();
    showChatError(error.message || "Unable to reach the IP-SAKTI backend.");
    addChat(
      "assistant",
      `${error.message} Check that the FastAPI backend is running and RAG dependencies are installed.`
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
  statusEl.textContent = "Computing SHA-256 fingerprint, extracting PDF pages, and embedding chunks…";

  try {
    const form = new FormData();
    form.append("file", file);
    const reindex = Boolean($("#reindex-checkbox")?.checked);
    const response = await fetch(`/api/documents/upload?reindex=${reindex}`, { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Upload failed.");
    if (payload.status === "duplicate") {
      statusEl.textContent = `Duplicate detected (${payload.filename}, doc_id=${payload.doc_id}): already indexed (${payload.chunks_indexed} chunks). Check "Re-index" to replace.`;
    } else {
      statusEl.textContent = `${payload.status === "reindexed" ? "Re-indexed" : "Indexed"} ${payload.filename}: ${payload.pages} pages, ${payload.chunks_indexed} chunks (${payload.doc_id}).`;
      fileInput.value = "";
      updateSelectedFilePreview(null);
      await loadSources();
    }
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
