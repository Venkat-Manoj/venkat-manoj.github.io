# IP-SAKTI Sahayak — RAG-Powered Ayurveda Intellectual Property Research Assistant

**Smart India Hackathon 2026 · Problem Statement 26045 · Team TRINETRA**  
**Status:** Working local full-stack Retrieval-Augmented Generation (RAG) application with persistent ChromaDB indexing, `all-MiniLM-L6-v2` embeddings, PDF ingestion, retrieved source cards, and optional Groq tool calling.

---

## 1. Project Overview

IP-SAKTI Sahayak is a document-grounded AI research assistant built for exploring intellectual property (patents, trademarks, traditional knowledge, TKDL, Access and Benefit Sharing) and regulatory concepts related to Ayurveda innovations. Every answer is backed by semantic retrieval from a persistent ChromaDB vector store with visible source filenames, page numbers, and clear separation between bundled sample practice data and user-uploaded PDFs.

---

## 2. Problem Statement

Ayurveda researchers, startups, and practitioners often struggle to navigate complex IP and regulatory considerations across patents, traditional knowledge prior-art checks, and product licensing. Generic LLMs frequently hallucinate statutes, citations, or legal rules. IP-SAKTI Sahayak solves this by grounding answers strictly in indexed source passages with page-level provenance and clear legal-boundary disclaimers.

---

## 3. Key Features

- **Semantic Vector Search (`all-MiniLM-L6-v2`):** Embeds text chunks locally using Sentence Transformers and stores normalized vectors in a persistent ChromaDB collection with cosine distance.
- **PDF Ingestion & Page Metadata:** Accepts selectable-text PDFs up to 15 MB (200 pages max) via drag-and-drop or file picker, extracts text page-by-page using `pypdf`, splits into overlapping chunks, and preserves exact filename and page metadata.
- **Clearly Labeled Sample Practice Data:** Seeds 6 introductory practice entries on first run, visibly tagged as `SAMPLE DATA` / `SAMPLE PRACTICE DATA — NOT OFFICIAL` so they are never mistaken for authoritative legal documents.
- **Retrieved Source Cards:** Displays structured evidence cards beneath each assistant answer showing source document name, page number, cosine distance, provenance badge, and exact passage excerpt.
- **Knowledge-Base & System Status Bar:** Shows live backend health, synthesis mode (`Groq + RAG` vs `Retrieval-Only Fallback`), indexed source count, total vector chunks, and embedding model.
- **Optional Groq Tool Calling:** Enforces a `search_knowledge` tool call for factual questions and instructs the LLM to treat retrieved passages as untrusted evidence and cite exact sources/pages.
- **Retrieval-Only Fallback:** Works without a Groq API key by returning ranked source passages and citations directly from ChromaDB.

---

## 4. Technology Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2, `python-multipart`, `python-dotenv`
- **Embeddings & Vector Store:** `sentence-transformers` (`sentence-transformers/all-MiniLM-L6-v2`), `chromadb` (persistent cosine index)
- **PDF Processing:** `pypdf`
- **LLM Integration:** Groq Python SDK (optional tool-calling over `openai/gpt-oss-20b` or configured model)
- **Frontend:** Vanilla HTML5, CSS3 (editorial warm-paper & botanical-green responsive layout), JavaScript (ES6+)
- **Testing & Packaging:** Pytest, FastAPI `TestClient`, Dockerfile

---

## 5. System Architecture

```mermaid
flowchart TD
    UI[Browser Research Workspace] -->|Upload PDF| API[FastAPI Backend]
    UI -->|POST /api/chat| API
    UI -->|GET /api/sources & /api/health| API
    API -->|pypdf Page Extraction| CHUNK[Overlapping Text Chunker]
    SEED[6 Sample Practice Entries] --> CHUNK
    CHUNK -->|all-MiniLM-L6-v2| CHROMA[(Persistent ChromaDB Cosine Store)]
    API --> AGENT[Optional Groq Tool-Calling Agent]
    AGENT -->|tool_call: search_knowledge| CHROMA
    CHROMA -->|Passages + Source/Page Metadata| AGENT
    CHROMA -->|Passages + Source/Page Metadata| FALLBACK[Retrieval-Only Fallback]
    AGENT --> RESP[Cited Answer + Retrieved Source Cards]
    FALLBACK --> RESP
    RESP --> UI
```

---

## 6. Folder Structure

```text
projects/IP-SAKTI-Sahayak/
├── .gitignore
├── Dockerfile
├── README.md
├── backend/
│   ├── .env.example
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── agent.py       # Groq RAG tool-calling & retrieval-only fallback
│   │   ├── knowledge.py   # Chunking, MiniLM embeddings, ChromaDB & sample seed
│   │   └── main.py        # FastAPI app, PDF upload, chat, sources & health API
│   └── tests/
│       ├── __init__.py
│       └── test_chunking.py
└── frontend/
    ├── app.js             # Chat UI, retrieved source cards, drag-drop PDF upload
    ├── index.html         # Research workspace, KB status bar & source library
    └── styles.css         # Warm-paper & deep-green editorial responsive styles
```

---

## 7. Installation Instructions

Python 3.10 or newer is recommended. The first embedding/retrieval run downloads `sentence-transformers/all-MiniLM-L6-v2` if not already cached locally.

```bash
cd projects/IP-SAKTI-Sahayak/backend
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
| `GROQ_API_KEY` | Optional Groq API key for RAG answer synthesis | *(unset — retrieval-only fallback)* |
| `GROQ_MODEL` | Groq chat model ID | `openai/gpt-oss-20b` |
| `EMBEDDING_MODEL` | Sentence Transformers model ID | `sentence-transformers/all-MiniLM-L6-v2` |
| `IP_SAKTI_DATA_DIR` | Directory for persistent ChromaDB storage | `../data` |
| `CORS_ORIGINS` | Comma-separated allowed browser origins | `http://127.0.0.1:8001,http://localhost:8001` |

---

## 9. How to Run the Backend

From `projects/IP-SAKTI-Sahayak/backend`:

```bash
uvicorn app.main:app --reload --port 8001
```

Interactive Swagger/OpenAPI documentation is available at `http://127.0.0.1:8001/docs`.

---

## 10. How to Run the Frontend

The FastAPI server mounts `frontend/` at `/assets` and serves `frontend/index.html` at the root URL (`/`). Once the backend is running on port `8001`, open:

```text
http://127.0.0.1:8001/
```

---

## 11. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Service health check, Groq mode, embedding model, vector store, and legal disclaimer |
| `GET` | `/api/sources` | Lists indexed sources with chunk counts and `is_demo` sample-data flags |
| `POST` | `/api/chat` | Accepts `{"message": "..."}` and returns grounded answer, citations, and mode |
| `POST` | `/api/documents/upload` | Accepts `multipart/form-data` (`file`) PDF upload, extracts text by page, and indexes chunks |
| `GET` | `/` | Serves the IP-SAKTI Sahayak web interface |

---

## 12. Testing Instructions

From `projects/IP-SAKTI-Sahayak/backend`:

```bash
pip install pytest httpx
pytest -v
```

The test suite validates text chunking and overlap bounds, invalid chunk parameter rejection, retrieval-only fallback without a Groq key, FastAPI health/sources/chat/frontend routes, and PDF upload validation (rejecting non-PDFs, empty files, and invalid PDF headers).

---

## 13. Limitations

- **Sample Starter Corpus:** The 6 built-in entries are unverified practice examples for demonstration only, not official statutes, IP India guidelines, or AYUSH regulations.
- **Not Legal Advice:** Outputs are educational research aids and must not be relied upon as formal legal advice or filing guidance.
- **Selectable-Text PDFs Only:** The `pypdf` ingestion pipeline requires text-based PDFs (up to 15 MB / 200 pages); scanned image-only PDFs without OCR text are rejected cleanly.
- **User-Supplied Verification:** Uploaded PDFs are indexed as provided without external validation of jurisdiction, authenticity, or effective dates.
- **Local Single-Tenant Design:** Intended for local research/portfolio demonstration without multi-user authentication or document-level access control.

---

## 14. Screenshots

When running locally at `http://127.0.0.1:8001/`:

- **Research Workspace (Left Column):** Live Knowledge-Base Status Bar (indexed sources, vector chunks, MiniLM model, synthesis mode), sample-data & legal disclaimer notice, interactive chat stream with prompt chips, and **Retrieved Source Cards** displaying page numbers, cosine distances, and sample/uploaded badges.
- **Ingestion & Source Rail (Right Column):** Drag-and-drop PDF upload card with file preview, Source Library inventory distinguishing `SAMPLE DATA` from `UPLOADED PDF`, and 3-step RAG pipeline overview.
