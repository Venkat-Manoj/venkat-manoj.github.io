# IP-SAKTI Sahayak — RAG-Powered Ayurveda Intellectual Property Research Assistant

[![CI — IP-SAKTI Sahayak](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/workflows/ci-ip-sakti.yml/badge.svg?branch=major-project-quality-upgrade)](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/workflows/ci-ip-sakti.yml)

**Smart India Hackathon 2026 · Problem Statement 26045 · Flagship Applied AI / RAG Project**  
**Status:** Local full-stack Retrieval-Augmented Generation (RAG) system with hybrid retrieval (Dense + BM25 RRF), calibrated cosine-distance refusal, programmatic citation verification, SHA-256 document lifecycle management, and reproducible evaluation reports. *(Not a publicly hosted legal service.)*

---

## 1. Project Overview

IP-SAKTI Sahayak is a document-grounded AI research assistant built for exploring intellectual property (patents, trademarks, traditional knowledge, TKDL, Access and Benefit Sharing) and regulatory concepts related to Ayurveda innovations. Every answer is grounded in indexed passages from a persistent ChromaDB vector store with hybrid lexical+dense retrieval, explicit cosine-distance refusal thresholds, programmatic `[E#]` citation validation, and transparent separation between bundled sample practice data and user-uploaded PDFs.

---

## 2. Problem Statement

Ayurveda researchers and startups navigating patents, Traditional Knowledge Digital Library (TKDL) prior-art checks, Access and Benefit Sharing (ABS), and AYUSH regulatory rules face severe hallucination risks when querying ungrounded LLMs. Generic chatbots fabricate statutory sections, invent page references, and answer out-of-scope queries confidently instead of refusing. IP-SAKTI Sahayak addresses this with strict evidence grounding, calibrated refusal, programmatic citation verification, and measurable retrieval/citation benchmarks.

---

## 3. What I Personally Implemented

- **Modular Retrieval Pipeline (`backend/app/retrieval.py`):** Implemented Okapi BM25 (`k1=1.5, b=0.75`), ChromaDB cosine similarity (`all-MiniLM-L6-v2`), Reciprocal Rank Fusion (`RRF`, `k=60`) hybrid retrieval, and an optional offline-safe Cross-Encoder reranker (`ENABLE_RERANKER`).
- **Calibrated Relevance Refusal (`backend/app/knowledge.py`):** Swept cosine-distance thresholds across answerable vs. out-of-scope/insufficient-evidence queries, calibrating `RELEVANCE_DISTANCE_THRESHOLD=0.55` to refuse ungrounded queries before synthesis.
- **Programmatic Citation Verification (`backend/app/citations.py` & `agent.py`):** Tagged retrieved chunks with stable evidence IDs (`E1..En`) wrapped in `<untrusted_evidence>` delimiters, required bracketed `[E#]` citations, programmatically rejected invented IDs / unverified pages / unverified source names, and verified source cards are always built from database results.
- **Document Fingerprinting & Lifecycle (`backend/app/knowledge.py` & `main.py`):** Added SHA-256 PDF deduplication (`doc_<sha256[:16]>`), deterministic chunk IDs (`{doc_id}_p{page}_c{chunk}`), cross-platform filename sanitization, explicit `?reindex=true` replacement, and targeted `DELETE /api/sources/{doc_id}` cleanup.
- **Evaluation Framework (`backend/evaluation/`):** Built a 36-query curated dataset (`dataset.json`), deterministic metrics (`metrics.py`), baseline comparisons (`baselines.py`), threshold sweep (`evaluate_retrieval.py`), and end-to-end citation/refusal evaluation (`evaluate_answers.py`).
- **Corpus Governance & Frontend UI:** Documented verified official Indian IP ingestion rules in [`docs/CORPUS_SOURCES.md`](docs/CORPUS_SOURCES.md) and built the responsive workspace with Retrieved Source Cards, duplicate/re-index controls, and source deletion.

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    UI[Browser Research Workspace] -->|POST /api/documents/upload| UPLOAD[SHA-256 Fingerprint & pypdf Extractor]
    UPLOAD -->|Duplicate Check / Chunking| CHROMA[(Persistent ChromaDB Cosine Store)]
    UI -->|DELETE /api/sources/doc_id| CHROMA
    UI -->|POST /api/chat| AGENT[Groq Tool-Calling Agent]
    AGENT -->|tool_call: search_knowledge| RET[Modular Retriever]
    RET -->|Dense Cosine| CHROMA
    RET -->|Okapi BM25| LEX[BM25 Lexical Scorer]
    CHROMA --> RRF[Reciprocal Rank Fusion + Optional Reranker]
    LEX --> RRF
    RRF -->|Distance <= 0.55| TAG[Assign E1..En + Untrusted XML Framing]
    RRF -->|No chunk <= 0.55| REFUSE[Insufficient-Evidence Refusal]
    TAG --> SYNTH[Groq Synthesis / Retrieval-Only Fallback]
    SYNTH --> VERIFY[Programmatic Citation Verifier]
    VERIFY -->|Valid [E#] + Source/Page| UI
    VERIFY -->|Invalid Citation Detected| FALLBACK[Safe Retrieval-Only Fallback]
```

---

## 5. Actual Folder Structure

```text
projects/IP-SAKTI-Sahayak/
├── .gitignore
├── Dockerfile
├── README.md
├── docs/
│   ├── CORPUS_SOURCES.md
│   └── screenshots/
│       └── ip-sakti-workspace.png
├── backend/
│   ├── .env.example
│   ├── .env.production.example
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── app/
│   │   ├── __init__.py
│   │   ├── agent.py          # Groq RAG tool calling, refusal & untrusted framing
│   │   ├── citations.py      # Evidence ID tagging & programmatic citation verifier
│   │   ├── knowledge.py      # SHA-256 fingerprinting, ChromaDB CRUD & relevance filter
│   │   ├── main.py           # FastAPI endpoints & bounded PDF validation
│   │   └── retrieval.py      # Dense, BM25, Hybrid RRF & optional CrossEncoder
│   ├── evaluation/
│   │   ├── README.md
│   │   ├── baselines.py
│   │   ├── dataset.json
│   │   ├── evaluate_answers.py
│   │   ├── evaluate_retrieval.py
│   │   ├── metrics.py
│   │   └── reports/
│   │       ├── answer_report.json
│   │       ├── answer_report.md
│   │       ├── retrieval_report.json
│   │       └── retrieval_report.md
│   └── tests/
│       ├── __init__.py
│       ├── test_chunking.py
│       ├── test_groq_integration.py
│       └── test_rag_pipeline.py
└── frontend/
    ├── app.js
    ├── index.html
    └── styles.css
```

---

## 6. Real Application Screenshot

![IP-SAKTI Sahayak Workspace with Live Groq + Hybrid RAG and Verified Citations](docs/screenshots/ip-sakti-workspace.png)

*Live local capture showing the Research Workspace in `GROQ + RAG` mode, `CITATIONS VERIFIED` header, `[E1] Traditional Knowledge Practice Guide · Page 3` Retrieved Source Card (`Cosine dist: 0.463`, `SAMPLE PRACTICE DATA`), and the 6-entry Source Library.*

---

## 7. Tech Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2, `python-multipart`, `python-dotenv`
- **Embeddings & Vector Store:** `sentence-transformers/all-MiniLM-L6-v2`, Persistent `chromadb` (cosine space)
- **Lexical & Fusion Retrieval:** Custom Okapi BM25 (`k1=1.5, b=0.75`), Reciprocal Rank Fusion (`k=60`), optional `CrossEncoder`
- **PDF Processing:** `pypdf`
- **LLM Synthesis:** Groq Python SDK (`openai/gpt-oss-20b`) with tool calling + retrieval-only fallback
- **Frontend:** Vanilla HTML5, CSS3, ES6 JavaScript
- **Testing & CI:** Pytest, FastAPI `TestClient`, GitHub Actions (`ci-ip-sakti.yml`)

---

## 8. Setup Instructions

```bash
cd projects/IP-SAKTI-Sahayak/backend
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Start the FastAPI backend & frontend from `projects/IP-SAKTI-Sahayak/backend`:

```bash
uvicorn app.main:app --reload --port 8001
```

Open `http://127.0.0.1:8001/` (Swagger docs at `http://127.0.0.1:8001/docs`).

### Deployment Preparation (Docker & Persistent Storage)

- **Dockerfile:** Configures `IP_SAKTI_DATA_DIR=/data` and `VOLUME ["/data"]` so ChromaDB persists across container restarts.
- **Production Config:** Copy `backend/.env.production.example` and inject `GROQ_API_KEY` via your platform secret store; restrict `CORS_ORIGINS` to your exact frontend origin(s).
- **Docker Build & Run:**
  ```bash
  docker build -t ip-sakti-sahayak ./projects/IP-SAKTI-Sahayak
  docker run --rm -p 8001:8001 -v ipsakti_data:/data -e GROQ_API_KEY="$GROQ_API_KEY" ip-sakti-sahayak
  ```

---

## 9. Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Optional Groq API key (loaded from `backend/.env` with `override=True`) | *(unset — retrieval-only mode)* |
| `GROQ_MODEL` | Groq model ID | `openai/gpt-oss-20b` |
| `EMBEDDING_MODEL` | Sentence Transformers model ID | `sentence-transformers/all-MiniLM-L6-v2` |
| `IP_SAKTI_DATA_DIR` | Directory for persistent ChromaDB storage | `../data` |
| `RETRIEVAL_MODE` | Retrieval backend (`dense`, `bm25`, `hybrid`) | `hybrid` |
| `RELEVANCE_DISTANCE_THRESHOLD` | Max Chroma cosine distance (`1 - cos_sim`) before refusal | `0.55` |
| `ENABLE_RERANKER` | Enable optional Cross-Encoder reranking (`true`/`false`) | `false` |
| `RERANKER_MODEL` | Cross-Encoder model ID when enabled | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `CORS_ORIGINS` | Comma-separated allowed browser origins | `http://127.0.0.1:8001,http://localhost:8001` |

---

## 10. API Documentation

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, Groq status, retrieval mode, relevance threshold, and disclaimer |
| `GET` | `/api/sources` | Lists indexed documents (`doc_id`, `doc_hash`, `source`, `is_demo`, `chunks`, `pages`) |
| `DELETE` | `/api/sources/{doc_id}` | Deletes all chunks for `doc_id` without affecting other indexed documents |
| `POST` | `/api/chat` | Runs relevance-checked retrieval + optional Groq tool calling with verified `[E#]` citations |
| `POST` | `/api/documents/upload?reindex=false` | Validates PDF (<=15 MB, <=200 pages), checks SHA-256 duplicate, extracts & indexes pages |

---

## 11. Unit Test Instructions

Offline unit tests run without internet access or API keys:

```bash
cd projects/IP-SAKTI-Sahayak/backend
pip install pytest httpx
pytest -v
```

Latest verified offline suite outcome: **15 passed, 1 skipped** (`test_groq_integration.py` skipped when `RUN_LIVE_GROQ_TESTS != 1`). Covers chunking, BM25, Hybrid RRF, CrossEncoder fallback, persistent ChromaDB CRUD, SHA-256 duplicate prevention, targeted deletion, Windows/POSIX filename sanitization, PDF size/page/scanned validation, prompt-injection resistance, citation verification (valid, invented IDs, wrong page, wrong source, uncited), and mocked Groq tool calling/fallback.

---

## 12. Integration Test Instructions

To run the optional live Groq RAG integration test using your local `backend/.env`:

```bash
# Windows PowerShell
$env:RUN_LIVE_GROQ_TESTS = "1"
pytest tests/test_groq_integration.py -v
```

Latest verified live run: **`test_live_groq_rag_tool_calling PASSED` (1 passed)** with `mode="groq-rag-tool-calling"` and verified `[E#]` citations.

---

## 13. Evaluation Results

Evaluated on [`evaluation/dataset.json`](backend/evaluation/dataset.json) (**36 curated queries**: 27 answerable across single- and multi-passage queries, 9 unanswerable out-of-scope / insufficient-evidence queries) on `Windows-11 · Python 3.13.13`. Full reports: [`retrieval_report.md`](backend/evaluation/reports/retrieval_report.md) and [`answer_report.md`](backend/evaluation/reports/answer_report.md).

### Retrieval & Chunking Comparison (`RELEVANCE_DISTANCE_THRESHOLD = 0.55`)

| Configuration | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Refusal Acc | Reranker Used | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Baseline A — Dense (`MiniLM-L6-v2`, 1100/160) | 6 | 0.7778 | 0.9259 | 0.9815 | 0.9148 | 0.9216 | 0.5556 | No (off) | 5.611 |
| Baseline B — BM25 Lexical (1100/160) | 6 | 0.8704 | 1.0000 | 1.0000 | 0.9815 | 0.9863 | 0.5556 | No (off) | 0.478 |
| Improved C — Hybrid RRF (Dense + BM25, 1100/160) | 6 | 0.8519 | 0.9815 | 1.0000 | 0.9568 | 0.9704 | 0.5556 | No (off) | 0.488 |
| Chunk Variant D — Hybrid RRF (220/40) | 12 | 0.8889 | 0.9630 | 1.0000 | 0.9815 | 0.9825 | 0.5556 | No (off) | 0.507 |
| Optional E — Hybrid RRF + CrossEncoder (1100/160) | 6 | 0.8519 | 0.9815 | 1.0000 | 0.9568 | 0.9704 | 0.5556 | No (uncached fallback) | 0.863 |

### End-to-End Answer & Citation Metrics (Deterministic Offline Mode, `hybrid`, `0.55`)

| Metric | Measured Score | Method |
|---|---:|---|
| Citation Precision | 0.6111 | Deterministic (cited doc IDs vs gold doc IDs) |
| Citation Recall | 1.0000 | Deterministic (gold doc IDs covered by citations) |
| Refusal Accuracy (Unanswerable) | 0.5556 | Deterministic (`mode == insufficient-evidence`) |
| Citation Verification Pass Rate | 1.0000 | Programmatic verifier |
| Lexical Grounding Overlap | 0.8023 | Surface token overlap proxy (not legal/human judgement) |

---

## 14. Design Decisions and Trade-offs

- **Why Hybrid RRF (`1100/160`) as default:** Dense retrieval alone scored `0.7778` Recall@1 (`0.9148` MRR), missing acronym-heavy queries (`TKDL`, `ABS`), while Hybrid RRF improved Recall@1 to `0.8519` (`0.9568` MRR) and preserved semantic coverage for paraphrased queries.
- **Why `RELEVANCE_DISTANCE_THRESHOLD=0.55`:** Across the empirical sweep (`0.45..0.95`), answerable queries had best cosine distances `[0.0436, 0.5073]`. Threshold `0.55` retains **100%** of answerable queries while rejecting **5/5** pure out-of-scope queries (`0.5556` overall unanswerable refusal at retrieval stage; domain-adjacent unanswerable queries like specific filing fees still match Ayurveda/patent vocabulary and rely on the LLM refusal prompt).
- **Why Cross-Encoder reranking is opt-in (`false` by default):** Requiring an uncached Cross-Encoder download at startup would make local cold starts slow and brittle offline; keeping it opt-in with graceful fallback preserves responsiveness.

---

## 15. Known Limitations

- **Starter Corpus Size:** The 6 bundled entries are practice-example data (~250–350 chars each), bounding the gold evaluation set to 36 strictly traceable queries. Expanding to 50–100+ queries requires ingesting official multi-page PDFs per [`docs/CORPUS_SOURCES.md`](docs/CORPUS_SOURCES.md).
- **Not Legal Advice:** Outputs are educational research aids and never substitute for official statutes or qualified IP counsel.
- **Selectable-Text PDFs Only:** Scanned image-only PDFs without embedded text are rejected cleanly (`HTTP 422`); OCR is not included.
- **Single-Tenant Local Design:** No user authentication or multi-tenant isolation is included in this local demo.

---

## 16. Future Scope

- Index verified official PDFs from India Code, CGPDTM, Ministry of AYUSH, and NBA and expand `dataset.json` to 100+ multi-page statutory queries.
- Add optional OCR ingestion (e.g., Tesseract / Surya) for scanned Gazette notifications.
- Add automated `--live-groq` faithfulness evaluation benchmarks when an API budget is allocated.
