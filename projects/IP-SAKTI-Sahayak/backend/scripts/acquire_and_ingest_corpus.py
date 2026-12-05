"""Reproducible official corpus acquisition, extraction, SHA-256 verification, and ChromaDB ingestion."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pypdf
import requests

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.knowledge import chunk_text, get_collection, ingest_chunks

MANIFEST_PATH = PROJECT_DIR / "docs" / "corpus_manifest.json"
DEFAULT_PDF_DIR = PROJECT_DIR / "data" / "official_pdfs"
DEFAULT_EXTRACTED_DIR = PROJECT_DIR / "data" / "extracted_text"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
}


def load_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def expand_page_ranges(total_pages: int, page_ranges: list[list[int]] | None) -> list[int]:
    """Return sorted 1-based page numbers to extract."""
    if not page_ranges:
        return list(range(1, total_pages + 1))
    selected: set[int] = set()
    for start, end in page_ranges:
        for p in range(max(1, int(start)), min(total_pages, int(end)) + 1):
            selected.add(p)
    return sorted(selected)


def download_and_verify_pdf(entry: dict[str, Any], pdf_dir: Path = DEFAULT_PDF_DIR) -> Path:
    """Download an official PDF if absent and verify its SHA-256 checksum."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    dest = pdf_dir / entry["local_filename"]
    if not dest.exists():
        resp = requests.get(entry["official_url"], headers=HEADERS, timeout=(10, 60))
        resp.raise_for_status()
        dest.write_bytes(resp.content)

    actual_sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    expected_sha = entry["sha256"]
    if actual_sha != expected_sha:
        raise ValueError(
            f"SHA-256 mismatch for {entry['local_filename']}: expected {expected_sha}, got {actual_sha}"
        )
    return dest


def extract_document_pages(
    entry: dict[str, Any],
    pdf_path: Path,
    extracted_dir: Path = DEFAULT_EXTRACTED_DIR,
) -> Path:
    """Extract page-level text into an intermediate JSONL artifact preserving original page numbers."""
    extracted_dir.mkdir(parents=True, exist_ok=True)
    reader = pypdf.PdfReader(pdf_path)
    if len(reader.pages) != int(entry["pdf_page_count"]):
        raise ValueError(
            f"Page count mismatch for {entry['local_filename']}: expected {entry['pdf_page_count']}, got {len(reader.pages)}"
        )

    pages_to_read = expand_page_ranges(len(reader.pages), entry.get("indexed_page_ranges"))
    out_path = extracted_dir / f"{entry['doc_id']}.jsonl"
    lines: list[str] = []
    for page_num in pages_to_read:
        text = (reader.pages[page_num - 1].extract_text() or "").strip()
        if not text:
            continue
        record = {
            "doc_id": entry["doc_id"],
            "short_id": entry["short_id"],
            "source": entry["title"],
            "page": int(page_num),
            "text": text,
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return out_path


def ingest_extracted_document(
    entry: dict[str, Any],
    extracted_path: Path,
    *,
    chunk_size: int = 1100,
    overlap: int = 160,
    collection=None,
    replace_existing: bool = True,
) -> int:
    """Chunk extracted page JSONL and upsert into ChromaDB with deterministic IDs & metadata."""
    chunks: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ingested_at = datetime.now(timezone.utc).isoformat()

    for line in extracted_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        page_num = int(row["page"])
        page_chunks = chunk_text(row["text"], chunk_size=chunk_size, overlap=overlap)
        for chunk_idx, part in enumerate(page_chunks, start=1):
            chunks.append(part)
            metadatas.append({
                "doc_id": entry["doc_id"],
                "doc_hash": entry["sha256"],
                "short_id": entry["short_id"],
                "source": entry["title"],
                "page": page_num,
                "chunk": chunk_idx,
                "source_type": "official-government-pdf",
                "issuing_authority": entry["issuing_authority"],
                "official_url": entry["official_url"],
                "jurisdiction": entry["jurisdiction"],
                "amendment_version": entry["amendment_version_info"],
                "reliability": "verified-official-source",
                "is_demo": False,
                "ingested_at": ingested_at,
            })

    return ingest_chunks(
        chunks,
        metadatas,
        doc_id=entry["doc_id"],
        replace_existing=replace_existing,
        collection=collection,
    )


def run_pipeline(
    *,
    download: bool = True,
    extract: bool = True,
    ingest: bool = True,
    chunk_size: int = 1100,
    overlap: int = 160,
    collection=None,
) -> list[dict[str, Any]]:
    manifest = load_manifest()
    col = collection if collection is not None else (get_collection() if ingest else None)
    summary: list[dict[str, Any]] = []

    for entry in manifest["official_documents"]:
        pdf_path = DEFAULT_PDF_DIR / entry["local_filename"]
        if download:
            pdf_path = download_and_verify_pdf(entry)
        extracted_path = DEFAULT_EXTRACTED_DIR / f"{entry['doc_id']}.jsonl"
        if extract:
            extracted_path = extract_document_pages(entry, pdf_path)
        chunk_count = 0
        if ingest:
            chunk_count = ingest_extracted_document(
                entry,
                extracted_path,
                chunk_size=chunk_size,
                overlap=overlap,
                collection=col,
            )
        summary.append({
            "doc_id": entry["doc_id"],
            "short_id": entry["short_id"],
            "title": entry["title"],
            "sha256": entry["sha256"],
            "chunks_indexed": chunk_count,
        })
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Acquire, verify, extract, and ingest official IP-SAKTI corpus.")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-extract", action="store_true")
    parser.add_argument("--no-ingest", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=1100)
    parser.add_argument("--overlap", type=int, default=160)
    args = parser.parse_args()
    out = run_pipeline(
        download=not args.no_download,
        extract=not args.no_extract,
        ingest=not args.no_ingest,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    print(json.dumps(out, indent=2))
