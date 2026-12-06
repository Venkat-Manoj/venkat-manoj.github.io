# IP-SAKTI Sahayak — RAG-Powered Indian IP & Ayurveda Regulatory Research Assistant

[![CI — IP-SAKTI Sahayak](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/workflows/ci-ip-sakti.yml/badge.svg?branch=main)](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/workflows/ci-ip-sakti.yml)

**Smart India Hackathon 2026 · Problem Statement 26045 · Flagship Applied AI / RAG Project**  
**Status:** Local full-stack Retrieval-Augmented Generation (RAG) system grounded in **9 official Indian statutory/regulatory PDFs (`1,069` indexed chunks)** with hybrid retrieval (Dense + BM25 RRF), real `CrossEncoder` reranking, val-calibrated cosine-distance refusal, strict claim-level `[E#]` citation verification, and SHA-256 document lifecycle management. *(Educational research tool; not a hosted legal service or legal advice.)*

---

## 1. Project Overview

IP-SAKTI Sahayak is a document-grounded AI research assistant built for exploring Indian intellectual property statutes (Patents Act 1970, Trade Marks Act 1999 & Madrid Amendment 2010, Biological Diversity Act 2002 / 2023 & ABS Regulations 2025, AYUSH/TK Patent Guidelines, and Drugs & Cosmetics ASU GMP Rules). Every answer is grounded in indexed passages from a persistent ChromaDB vector store with hybrid lexical+dense retrieval, optional Cross-Encoder reranking, calibrated cosine-distance refusal thresholds, programmatic claim-level `[E#]` citation verification, and explicit provenance labels (`OFFICIAL STATUTE`, `USER-UPLOADED PDF`, vs. the 6 non-authoritative `DEMO_KNOWLEDGE` practice examples).

---

## 2. Problem Statement

Researchers and AYUSH startups navigating patentability exclusions (Section 3(d)/(e)/(p)), Traditional Knowledge Digital Library (TKDL) prior-art screening, Biological Diversity Act Section 6/7 NBA/SBB clearances, and ASU GMP licensing face severe hallucination risks from ungrounded LLMs. Generic chatbots fabricate section numbers, mix statutes across pages, and answer out-of-scope or missing-fee questions instead of abstaining. IP-SAKTI Sahayak addresses this with traceable primary-source ingestion, val-calibrated refusal, strict claim-by-claim citation integrity checks, and empirical retrieval/claim-audit reporting.

---

## 3. Official Corpus & Reproducible Ingestion

- **Authoritative Corpus (`docs/corpus_manifest.json` & `docs/CORPUS_SOURCES.md`):** Acquired **9 primary Government of India / CGPDTM / NBA / India Code PDFs** (`.gov.in` / `.nic.in`), recorded full SHA-256 checksums, issuing authorities, portal URLs, and amendment versions, and separated raw PDFs (`data/official_pdfs/`, gitignored), extracted page-preserving JSONL (`data/extracted_text/`, gitignored), and persistent ChromaDB chunks (`data/chroma/`).
- **Indexed Scale (`1100/160` default chunking):** **1,069 verified chunks** across 9 official documents (`patents_act_1970`: 282, `patents_2nd_amendment_rules_2024`: 12, `guidelines_ayush_inventions_2025`: 45, `guidelines_tk_biological_2012`: 33, `trade_marks_act_1999`: 208, `trade_marks_amendment_act_2010`: 20, `biological_diversity_act_2002_amended_2023`: 269, `sbb_abs_model_guidelines`: 49, `drugs_cosmetics_act_asu_gmp`: 151).
- **Reproducible Pipeline (`backend/scripts/acquire_and_ingest_corpus.py`):** Verifies exact SHA-256 digests and PDF page counts, extracts page ranges preserving original statutory PDF page numbers (`[[26, 33], [177, 195], [553, 574]]` for ASU sections of Drugs & Cosmetics Act/Rules), chunks text (`1100/160`), and indexes chunks cleanly.
- **Starter Practice Corpus Separation:** The 6 original `DEMO_KNOWLEDGE` passages remain clearly tagged `source_type="practice-example"`, `is_demo=True`, `reliability="unverified-demo-data"` and are strictly excluded from official corpus evaluation.

---

## 4. What I Personally Implemented

- **Modular Hybrid & Cross-Encoder Retrieval (`backend/app/retrieval.py` & `knowledge.py`):** Implemented Okapi BM25 (`k1=1.5, b=0.75`), ChromaDB cosine similarity (`sentence-transformers/all-MiniLM-L6-v2`) with snapshot-cached normalized NumPy matrix scoring, Reciprocal Rank Fusion (`k=60`) attaching exact dense cosine distances to BM25-only hits so threshold gating is never bypassed, and real `cross-encoder/ms-marco-MiniLM-L-6-v2` (`sentence-transformers 5.7.0`) reranking over the top-12 fused candidates down to `top_k`.
- **Leak-Free Multi-Split Benchmark (`backend/evaluation/dataset_official.json`):** Built **78 traceable questions** over the 9 official documents (`dev=14`, `val=24`, held-out `test=40` with 28 answerable across 7 statutory/query categories, 6 `out_of_scope`, and 6 `insufficient_evidence`). Verified `leak_free=True` (`0` shared `(doc_id, page)` or `passage_group` across splits; max val-test content Jaccard `0.30`). Preserved legacy `dataset.json` (36 starter-corpus queries) separately.
- **Val-Calibrated Refusal (`backend/evaluation/evaluate_retrieval.py`):** Swept cosine-distance thresholds on **`val` ONLY** (`0.40..0.90`, step `0.02`), froze the selected threshold (`0.42` for Hybrid RRF), and evaluated held-out **`test`** with full confusion matrix (`TP`, `FP`, `TN`, `FN`) plus separate `out_of_scope` vs. domain-adjacent `insufficient_evidence` breakdown.
- **Claim-Level Citation Integrity & Human Faithfulness Audit (`backend/app/citations.py`, `agent.py`, `evaluation/claim_audit.json`):**
  - Separated **citation integrity** (strict claim-by-claim pairing verifying that `E1`'s cited source/page matches ONLY `E1` and never `E2`) from **claim support** (`lexical_grounding_overlap` explicitly labelled as a surface token-overlap heuristic, never factual faithfulness).
  - Updated Groq tool calling (`openai/gpt-oss-20b`) to handle follow-up search refinement turns without `Tool choice is none` 400 errors, sanitize `<untrusted_evidence>` XML boundaries, enforce structured JSON claim attribution or abstention, fail fast on daily TPD exhaustion, and reject unverified claims cleanly to `retrieval-only-fallback`.
  - Audited **32 factual claims** manually across live Groq RAG answers (`evaluation/reports/claim_audit_report.md`).
- **SHA-256 Document Lifecycle & Security (`backend/app/knowledge.py` & `main.py`):** Deterministic `doc_<sha256[:16]>` IDs, `{doc_id}_p{page}_c{chunk}` IDs, cross-platform filename sanitization, duplicate upload detection, `?reindex=true` replacement, and targeted `DELETE /api/sources/{doc_id}`.

---

## 5. Architecture Diagram

```mermaid
flowchart TD
    MANIFEST[docs/corpus_manifest.json] -->|acquire_and_ingest_corpus.py| CHROMA[(Persistent ChromaDB Cosine Store)]
    UI[Browser Research Workspace] -->|POST /api/documents/upload| UPLOAD[SHA-256 Fingerprint & pypdf Extractor]
    UPLOAD -->|Duplicate Check / Chunking| CHROMA
    UI -->|DELETE /api/sources/doc_id| CHROMA
    UI -->|POST /api/chat| AGENT[Groq Tool-Calling Agent]
    AGENT -->|tool_call: search_knowledge| RET[Modular Retriever]
    RET -->|Dense Cosine| CHROMA
    RET -->|Okapi BM25| LEX[BM25 Lexical Scorer]
    CHROMA --> RRF[Reciprocal Rank Fusion pool=12 + Optional CrossEncoder]
    LEX --> RRF
    RRF -->|Distance <= threshold| TAG[Assign E1..En + Untrusted XML Framing]
    RRF -->|No chunk <= threshold| REFUSE[Insufficient-Evidence Refusal]
    TAG --> SYNTH[Groq JSON Synthesis / Retrieval-Only Fallback]
    SYNTH --> VERIFY[Claim-Level Citation Integrity Verifier]
    VERIFY -->|Valid ID <-> Source/Page Pairing| UI
    VERIFY -->|Mismatch or Uncited Claim| FALLBACK[Safe Retrieval-Only Fallback]
```

---

## 6. Actual Folder Structure

```text
projects/IP-SAKTI-Sahayak/
├── .gitignore
├── Dockerfile
├── README.md
├── docs/
│   ├── CORPUS_SOURCES.md
│   ├── corpus_manifest.json              # 9 official .gov.in/.nic.in PDF provenance + SHA-256
│   └── screenshots/
│       └── ip-sakti-workspace.png
├── backend/
│   ├── .env.example
│   ├── .env.production.example
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── scripts/
│   │   └── acquire_and_ingest_corpus.py  # Reproducible fetch, SHA-256 check, page JSONL & Chroma ingest
│   ├── app/
│   │   ├── __init__.py
│   │   ├── agent.py                      # Groq multi-turn tool calling, abstention & safe fallback
│   │   ├── citations.py                  # Claim-level ID <-> (source, page) integrity verifier
│   │   ├── knowledge.py                  # Snapshot cosine/BM25 retrieval, SHA-256 CRUD & threshold gate
│   │   ├── main.py                       # FastAPI endpoints & bounded PDF validation
│   │   └── retrieval.py                  # Okapi BM25, Hybrid RRF & CrossEncoder reranker
│   ├── evaluation/
│   │   ├── README.md
│   │   ├── baselines.py
│   │   ├── claim_audit.json              # 32 manually audited factual claims
│   │   ├── dataset.json                  # Legacy 36-query starter practice benchmark
│   │   ├── dataset_official.json         # 78-query official corpus benchmark (dev=14, val=24, test=40)
│   │   ├── evaluate_answers.py
│   │   ├── evaluate_retrieval.py
│   │   ├── metrics.py
│   │   └── reports/
│   │       ├── claim_audit_report.md
│   │       ├── official_answer_report.json
│   │       ├── official_answer_report.md
│   │       ├── official_retrieval_report.json
│   │       ├── official_retrieval_report.md
│   │       ├── answer_report.json        # Legacy starter report
│   │       ├── answer_report.md
│   │       ├── retrieval_report.json
│   │       └── retrieval_report.md
│   └── tests/
│       ├── __init__.py
│       ├── test_chunking.py
│       ├── test_corpus_ingestion.py
│       ├── test_groq_integration.py
│       └── test_rag_pipeline.py
└── frontend/
    ├── app.js
    ├── index.html
    └── styles.css
```

---

## 7. Real Application Screenshot

![IP-SAKTI Sahayak Workspace with Live Groq + Hybrid RAG and Verified Citations](docs/screenshots/ip-sakti-workspace.png)

*Live local capture showing the Research Workspace in `GROQ + RAG` mode, `CITATIONS VERIFIED` header, `[E1]` Retrieved Source Card with Chroma cosine distance (`Cosine dist`), and Source Library controls.*

---

## 8. Tech Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn, Pydantic v2, `python-multipart`, `python-dotenv`, `numpy`
- **Embeddings & Reranking:** `sentence-transformers/all-MiniLM-L6-v2`, `cross-encoder/ms-marco-MiniLM-L-6-v2` (`sentence-transformers 5.7.0`), Persistent `chromadb` (cosine space)
- **Lexical & Fusion Retrieval:** Custom Okapi BM25 (`k1=1.5, b=0.75`), Reciprocal Rank Fusion (`k=60`)
- **PDF Processing:** `pypdf`
- **LLM Synthesis:** Groq Python SDK (`openai/gpt-oss-20b`) with tool calling + retrieval-only fallback
- **Frontend:** Vanilla HTML5, CSS3, ES6 JavaScript
- **Testing & CI:** Pytest, FastAPI `TestClient`, GitHub Actions (`ci-ip-sakti.yml`)

---

## 9. Setup & Corpus Acquisition Instructions

```bash
cd projects/IP-SAKTI-Sahayak/backend
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux:      source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Download & verify SHA-256 of the 9 official statutory PDFs and populate ChromaDB:
python scripts/acquire_and_ingest_corpus.py
```

Start the FastAPI backend & frontend from `projects/IP-SAKTI-Sahayak/backend`:

```bash
uvicorn app.main:app --reload --port 8001
```

Open `http://127.0.0.1:8001/` (Swagger docs at `http://127.0.0.1:8001/docs`).

### Deployment Preparation (Docker & Persistent Storage)

- **Dockerfile:** Configures `IP_SAKTI_DATA_DIR=/data` and `VOLUME ["/data"]` so ChromaDB persists across container restarts.
- **Production Config:** Copy `backend/.env.production.example` and inject `GROQ_API_KEY` via your platform secret store; restrict `CORS_ORIGINS` to your exact frontend origin(s).

---

## 10. Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY` | Optional Groq API key (loaded from `backend/.env` with `override=True`) | *(unset — retrieval-only mode)* |
| `GROQ_MODEL` | Groq model ID | `openai/gpt-oss-20b` |
| `EMBEDDING_MODEL` | Sentence Transformers model ID | `sentence-transformers/all-MiniLM-L6-v2` |
| `IP_SAKTI_DATA_DIR` | Directory for persistent ChromaDB storage | `../data` |
| `RETRIEVAL_MODE` | Retrieval backend (`dense`, `bm25`, `hybrid`) | `hybrid` |
| `RELEVANCE_DISTANCE_THRESHOLD` | Max Chroma cosine distance (`1 - cos_sim`) before refusal | `0.45` |
| `ENABLE_RERANKER` | Enable optional Cross-Encoder reranking (`true`/`false`) | `false` |
| `RERANKER_MODEL` | Cross-Encoder model ID when enabled | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `CORS_ORIGINS` | Comma-separated allowed browser origins | `http://127.0.0.1:8001,http://localhost:8001` |

---

## 11. API Documentation

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, Groq status, retrieval mode, relevance threshold, and disclaimer |
| `GET` | `/api/sources` | Lists indexed documents (`doc_id`, `doc_hash`, `source`, `source_type`, `is_demo`, `chunks`, `pages`) |
| `DELETE` | `/api/sources/{doc_id}` | Deletes all chunks for `doc_id` without affecting other indexed documents |
| `POST` | `/api/chat` | Runs relevance-checked retrieval + optional Groq tool calling with verified `[E#]` citations |
| `POST` | `/api/documents/upload?reindex=false` | Validates PDF (<=15 MB, <=200 pages), checks SHA-256 duplicate, extracts & indexes pages |

---

## 12. Test Instructions & Latest Verified Outcomes

### Offline Unit, Ingestion & API Tests (No API Key or Internet)

```bash
cd projects/IP-SAKTI-Sahayak/backend
pip install pytest httpx
pytest -v
```

Latest verified offline suite: **25 passed, 2 skipped** (`test_groq_integration.py` and `test_optional_live_groq_end_to_end` skipped when `RUN_LIVE_GROQ_TESTS != 1`). Covers manifest provenance, SHA-256 mismatch & page-count guards, page-range extraction, dataset split anti-leakage, Dense/BM25/Hybrid/CrossEncoder ranking, BM25 distance propagation, claim-level cross-document `(source, page)` mismatch rejection, structured `insufficient_evidence` abstention, XML tag escaping, filename sanitization, PDF validation, and mocked Groq fallback.

### Optional Live Groq Integration Test

```powershell
$env:RUN_LIVE_GROQ_TESTS = "1"
pytest tests/test_groq_integration.py -v
```

---

## 13. Official Statutory Corpus Evaluation Results

Evaluated on [`dataset_official.json`](backend/evaluation/dataset_official.json) (**78 questions**: `dev=14`, `val=24` calibration split, held-out `test=40` with 28 answerable, 6 `out_of_scope`, 6 `insufficient_evidence`; `leak_free=True`) on `Windows-11 · Python 3.13.13`. Thresholds were tuned strictly on `val` (`0.40..0.90`, step `0.02`) and frozen before evaluating held-out `test`. Full reports: [`official_retrieval_report.md`](backend/evaluation/reports/official_retrieval_report.md), [`official_answer_report.md`](backend/evaluation/reports/official_answer_report.md), and [`claim_audit_report.md`](backend/evaluation/reports/claim_audit_report.md).

### Held-Out Test Set Retrieval & Chunking Comparison (`top_k=5`, `pool=12` for Hybrid/Reranker)

| Configuration | Chunks | Doc R@1 | Doc R@5 | Doc MRR | Page R@1 | Page R@5 | Page MRR | Page nDCG@5 | Reranker Used | Mean ms/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Baseline A — Dense (`MiniLM-L6-v2`, 1100/160) | 1069 | 0.7143 | 0.8929 | 0.7976 | 0.2500 | 0.5476 | 0.3554 | 0.3966 | No | 111.45 |
| Baseline B — BM25 Lexical (1100/160) | 1069 | 0.7857 | 0.9643 | 0.8601 | 0.5357 | 0.7857 | 0.6560 | 0.6886 | No | 135.40 |
| Improved C — Hybrid RRF (Dense + BM25, 1100/160) | 1069 | 0.8214 | 0.9643 | 0.8810 | 0.3333 | 0.7619 | 0.5327 | 0.5788 | No | 125.03 |
| Chunk Variant D — Hybrid RRF (600/100) | 1898 | 0.7857 | 0.9286 | 0.8512 | 0.3571 | 0.7857 | 0.5071 | 0.5751 | No | 124.88 |
| Reranked E — Hybrid RRF + CrossEncoder (`ms-marco-MiniLM-L-6-v2`, 1100/160) | 1069 | 0.7857 | 0.9286 | 0.8452 | 0.4643 | 0.7976 | 0.6161 | 0.6430 | **Yes** | 3,567.93 |

Page Recall@5 is macro-averaged across the 28 answerable held-out test queries. For each query it measures the fraction of relevant document-page pairs retrieved in the top five; a query may have multiple relevant pages.

*\*End-to-end test loop timing on CPU across 40 queries including cold model warm-up overhead inside the Cross-Encoder pass (`val=84.17s`, `test=142.717s` (mean `3,567.93 ms/query`); batched `encoder.predict` alone was ~4.5s for the query pool on CPU).*

### Val-Calibrated Refusal Calibration & Held-Out Test Confusion Matrix

On `val` (`Hybrid RRF 1100/160`), answerable best distances ranged `[0.2015, 0.3625]`, `out_of_scope` ranged `[0.5506, 0.7493]`, and domain-adjacent `insufficient_evidence` ranged `[0.3255, 0.4767]`, selecting frozen threshold **`0.42`** (`val` balanced accuracy `0.8750`).

| Configuration | Frozen Thresh | TP | FP | TN | FN | Recall | Specificity | Precision | Bal. Acc | OOS Refusal | Insuff. Ev. Refusal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A — Dense (1100/160) | 0.42 | 27 | 2 | 10 | 1 | 0.9643 | 0.8333 | 0.9310 | 0.8988 | 1.0000 | 0.6667 |
| Baseline B — BM25 Lexical (1100/160) | 0.40 | 22 | 0 | 12 | 6 | 0.7857 | 1.0000 | 1.0000 | 0.8929 | 1.0000 | 1.0000 |
| Improved C — Hybrid RRF (1100/160) | 0.42 | 27 | 2 | 10 | 1 | 0.9643 | 0.8333 | 0.9310 | 0.8988 | 1.0000 | 0.6667 |
| Chunk Variant D — Hybrid RRF (600/100) | 0.40 | 27 | 2 | 10 | 1 | 0.9643 | 0.8333 | 0.9310 | 0.8988 | 1.0000 | 0.6667 |
| Reranked E — Hybrid RRF + CrossEncoder (1100/160) | 0.42 | 27 | 2 | 10 | 1 | 0.9643 | 0.8333 | 0.9310 | 0.8988 | 1.0000 | 0.6667 |

### End-to-End Live Groq + Cross-Encoder Answer Run (`official_answer_report.md`, `test=40`, `threshold=0.42`)

- **Citation Integrity Pass Rate (strict claim pairing):** `0.9750` (1 strict cross-source guard fallback on `OQ41`)
- **Unanswerable Refusal Rate (`mode == insufficient-evidence`):** **`1.0000`** (`6/6` `out_of_scope` + `6/6` domain-adjacent `insufficient_evidence` refused end-to-end)
- **Doc Citation Precision / Recall:** `0.4821` / `0.5000` (`13` live Groq RAG answers, `3` retrieval-only fallbacks, `24` abstentions — strict `0.42` pruning after LLM keyword-query rewrites caused false refusals on answerable queries, motivating `DEFAULT_RELEVANCE_THRESHOLD=0.45` and natural-language query fallback in `agent.py`).
- **Lexical Grounding Overlap:** `0.5794` *(deterministic token-overlap proxy only, not factual faithfulness)*.

### Manual Claim-Level Faithfulness Audit (`32` Real Generated Claims, `claim_audit_report.md`)

- **`supported`:** **20 / 32 (62.5%)** — proposition and statutory scope faithfully match cited PDF pages.
- **`partially_supported`:** **9 / 32 (28.1%)** — substantive rule accurate, but omitted a statutory exception or drifted on nearby subsection numbers split across chunks (e.g., attributing Section 25(4) restoration to `26(3)`, or Section 30(1)/(2) exceptions to `29(1)/(2)`).
- **`unsupported`:** **3 / 32 (9.4%)** — standing inversion in Section 25 oppositions (`CA02`, `CA03`) and cross-page RECS vs. Controller screening misattribution (`CA10`), despite passing automated `[E#]` + page citation checks.

---

## 14. Design Decisions, Latency Trade-offs & Known Limitations

- **Hybrid RRF vs. BM25 vs. Cross-Encoder Trade-off:** Pure `all-MiniLM-L6-v2` dense retrieval achieved `0.2500` Page R@1 (`0.3554` Page MRR) on 50–150 page statutes. In the official 40-query comparison, standalone BM25 had the highest Page MRR (`0.6560`), while Hybrid RRF had the highest Doc MRR (`0.8810`) at `125.03 ms/query`. The older 36-query starter benchmark reported BM25's best overall MRR (`0.9815`); its metric is not directly comparable to the official report's separate document/page MRR. Adding `cross-encoder/ms-marco-MiniLM-L-6-v2` raised Page R@1 from `0.3333` to `0.4643` and Page R@5 to `0.7976`, at a measured CPU test-loop mean of `3.57 s/query` (`3,567.93 ms/query`, 40 held-out queries, model warm-up included), so `ENABLE_RERANKER` defaults to `false` for local interactive use.
- **Known Failure Modes Documented in Reports:**
  1. Domain-adjacent `insufficient_evidence` queries (e.g., Form 27 / Rule 29A or Class 5 rupee fee tables absent from the 9 indexed PDFs) produce lower cosine distances (`[0.3255, 0.4767]`) than pure out-of-scope queries (`[0.5506, 0.7493]`), accounting for `FP=2` at the retriever gate alone (`0.6667` specificity on those negatives vs. `1.0000` end-to-end when paired with grounded LLM abstention).
  2. LLM keyword-compressed `search_knowledge` queries can raise MiniLM cosine distance above `0.42`; `agent.py` now retries with the original natural-language question when the rewritten search returns `[]`.
  3. Mid-section `1100`-character splits without heading carry-over can induce adjacent subsection numbering drift (detected in the 32-claim human audit).
- **Not Legal Advice / No OCR:** Outputs are educational research aids; image-only PDFs without selectable text return `HTTP 422`.
