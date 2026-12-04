from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env", override=True)

from .agent import run_ip_sakti_agent
from .knowledge import (
    chunk_text,
    compute_file_sha256,
    delete_source,
    find_document_by_hash,
    get_relevance_threshold,
    get_retrieval_mode,
    ingest_chunks,
    list_sources,
    make_doc_id,
    sanitize_filename,
    search_knowledge,
)

BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / "frontend"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_PDF_PAGES = 200

app = FastAPI(
    title="IP-SAKTI Sahayak API",
    version="1.1.0",
    description="Document-grounded RAG assistant for Ayurveda IP and regulatory research. Educational use only.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://127.0.0.1:8001,http://localhost:8001").split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=3, max_length=1600)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "IP-SAKTI Sahayak",
        "groq_enabled": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "groq_model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip(),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        "vector_store": "ChromaDB",
        "retrieval_mode": get_retrieval_mode(),
        "relevance_distance_threshold": get_relevance_threshold(),
        "reranker_enabled": os.getenv("ENABLE_RERANKER", "false").strip().lower() == "true",
        "disclaimer": "Educational document retrieval, not legal advice.",
    }


@app.get("/api/sources")
def sources():
    try:
        return {"sources": list_sources()}
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Install the RAG dependencies before starting IP-SAKTI.") from exc


@app.delete("/api/sources/{doc_id}")
def remove_source(doc_id: str):
    try:
        deleted_chunks = delete_source(doc_id)
        return {"status": "deleted", "doc_id": doc_id, "deleted_chunks": deleted_chunks}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Install the RAG dependencies before deleting documents.") from exc


@app.post("/api/chat")
def chat(payload: ChatRequest):
    try:
        return run_ip_sakti_agent(payload.message, search_knowledge)
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="RAG dependencies are missing. Install backend/requirements.txt.") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="The document retrieval service could not process this request.") from exc


@app.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    reindex: bool = Query(default=False, description="Set true to replace an existing document with the same SHA-256."),
):
    raw_filename = (file.filename or "").strip()
    if not raw_filename.lower().endswith(".pdf") or file.content_type not in {"application/pdf", "application/octet-stream", None}:
        raise HTTPException(status_code=415, detail="Upload a PDF document.")
    filename = sanitize_filename(raw_filename)

    # Read bounded chunks after framework multipart buffering so oversized files fail fast at MAX_UPLOAD_BYTES.
    buffer = bytearray()
    chunk_read_size = 256 * 1024
    while True:
        part = await file.read(chunk_read_size)
        if not part:
            break
        buffer.extend(part)
        if len(buffer) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="PDF exceeds the 15 MB upload limit.")

    raw = bytes(buffer)
    if not raw:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="The uploaded file does not have a valid PDF header.")

    doc_hash = compute_file_sha256(raw)
    doc_id = make_doc_id(doc_hash)

    try:
        existing = find_document_by_hash(doc_hash)
        if existing and not reindex:
            return {
                "status": "duplicate",
                "doc_id": existing.get("doc_id") or doc_id,
                "doc_hash": doc_hash,
                "filename": existing.get("source") or filename,
                "chunks_indexed": existing.get("chunks", 0),
                "notice": "An identical PDF (same SHA-256 fingerprint) is already indexed. Enable re-index to replace it.",
            }

        from pypdf import PdfReader
        reader = PdfReader(BytesIO(raw))
        if len(reader.pages) > MAX_PDF_PAGES:
            raise HTTPException(status_code=413, detail=f"PDF exceeds the {MAX_PDF_PAGES}-page limit.")

        ingested_at = datetime.now(timezone.utc).isoformat()
        chunks: list[str] = []
        metadata: list[dict] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            page_chunks = chunk_text(text)
            for chunk_index, chunk in enumerate(page_chunks, start=1):
                chunks.append(chunk)
                metadata.append({
                    "doc_id": doc_id,
                    "doc_hash": doc_hash,
                    "source": filename,
                    "page": int(page_number),
                    "chunk": int(chunk_index),
                    "source_type": "uploaded-pdf",
                    "reliability": "user-supplied-review-required",
                    "is_demo": False,
                    "ingested_at": ingested_at,
                })
        if not chunks:
            raise HTTPException(status_code=422, detail="No selectable text was found. OCR-only/scanned PDFs are not supported by this uploader.")

        count = ingest_chunks(chunks, metadata, doc_id=doc_id, replace_existing=bool(existing and reindex))
        return {
            "status": "reindexed" if existing else "indexed",
            "doc_id": doc_id,
            "doc_hash": doc_hash,
            "filename": filename,
            "pages": len(reader.pages),
            "chunks_indexed": count,
            "notice": "Uploaded content is user-supplied. Verify authenticity, date and jurisdiction before relying on it.",
        }
    except HTTPException:
        raise
    except ImportError as exc:
        raise HTTPException(status_code=503, detail="Install pypdf and the RAG dependencies.") from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail="Could not extract or index this PDF. Check that it is a valid text-based PDF.") from exc


if FRONTEND_DIR.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR), name="assets")

    @app.get("/", include_in_schema=False)
    def frontend():
        return FileResponse(FRONTEND_DIR / "index.html")
