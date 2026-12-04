"""Persistent RAG index with explicit source provenance.

The bundled six-entry corpus is demonstration/practice text from the supplied notebook,
not authoritative legal or regulatory material. Upload trusted source documents before relying
on retrieval for domain research.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import os
import re
import uuid

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("IP_SAKTI_DATA_DIR", str(BASE_DIR / "data")))
CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION_NAME = "ip_sakti_knowledge"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

DEMO_KNOWLEDGE = [
    {
        "text": "Intellectual Property protection for Ayurveda innovations can involve different IP categories depending on the nature of the innovation. Potential categories include patents, trademarks, geographical indications, copyrights, industrial designs and trade secrets.",
        "source": "Ayurveda IP Practice Guide", "page": 1,
    },
    {
        "text": "A patent generally concerns an invention that satisfies the applicable legal requirements for patentability. When an Ayurveda-related innovation involves a new technical process, formulation-related technology or other potentially patentable subject matter, the applicant should first evaluate the applicable patent requirements and exclusions.",
        "source": "Patent Guidance Practice Document", "page": 2,
    },
    {
        "text": "Traditional knowledge can create challenges for intellectual property protection because existing traditional knowledge may affect novelty and prior-art analysis. Traditional Knowledge Digital Library (TKDL) information can be relevant when investigating whether Ayurveda knowledge has already been documented.",
        "source": "Traditional Knowledge Practice Guide", "page": 3,
    },
    {
        "text": "Access and Benefit Sharing (ABS) may become relevant when biological resources or associated traditional knowledge are accessed. Compliance requirements depend on the applicable legal framework, the nature of the resource, and the purpose of access or commercialisation.",
        "source": "ABS Practice Guide", "page": 4,
    },
    {
        "text": "Trademark protection is generally concerned with signs that distinguish the goods or services of one entity from those of others. An Ayurveda business may consider trademark protection for a brand name, logo or other distinctive identifier, subject to applicable law.",
        "source": "Trademark Practice Guide", "page": 5,
    },
    {
        "text": "Regulatory classification of an Ayurveda product should not automatically be treated as an intellectual property question. Product classification, licensing, manufacturing requirements and IP protection are separate but potentially connected regulatory considerations.",
        "source": "Ayurveda Regulatory Practice Guide", "page": 6,
    },
]


def chunk_text(text: str, chunk_size: int = 1100, overlap: int = 160) -> list[str]:
    """Split extracted source text into overlapping chunks without empty chunks."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be smaller than chunk_size")
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            boundary = cleaned.rfind(" ", start + int(chunk_size * 0.65), end)
            if boundary > start:
                end = boundary
        part = cleaned[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


@lru_cache(maxsize=1)
def get_embedding_model():
    from sentence_transformers import SentenceTransformer
    try:
        return SentenceTransformer(EMBEDDING_MODEL, local_files_only=True)
    except Exception:
        return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_collection():
    import chromadb
    data_dir = Path(os.getenv("IP_SAKTI_DATA_DIR", str(DATA_DIR)))
    chroma_dir = data_dir / "chroma"
    data_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "description": "IP-SAKTI document retrieval index"},
    )


def _embed(texts: list[str]) -> list[list[float]]:
    vectors = get_embedding_model().encode(texts, normalize_embeddings=True)
    return vectors.tolist()


def ingest_chunks(chunks: list[str], metadatas: list[dict[str, Any]]) -> int:
    if not chunks:
        return 0
    if len(chunks) != len(metadatas):
        raise ValueError("Every text chunk must have matching metadata.")
    collection = get_collection()
    ids = [f"chunk_{uuid.uuid4().hex}" for _ in chunks]
    collection.upsert(ids=ids, documents=chunks, embeddings=_embed(chunks), metadatas=metadatas)
    return len(chunks)


def seed_demo_knowledge() -> int:
    collection = get_collection()
    if collection.count() > 0:
        return 0
    documents = [item["text"] for item in DEMO_KNOWLEDGE]
    metadata = [{
        "source": item["source"],
        "page": int(item["page"]),
        "source_type": "practice-example",
        "reliability": "unverified-demo-data",
        "is_demo": True,
    } for item in DEMO_KNOWLEDGE]
    ids = [f"demo_doc_{index}" for index in range(len(documents))]
    collection.upsert(ids=ids, documents=documents, embeddings=_embed(documents), metadatas=metadata)
    return len(documents)


def search_knowledge(query: str, n_results: int = 4) -> list[dict[str, Any]]:
    query = (query or "").strip()
    if not query:
        return []
    collection = get_collection()
    if collection.count() == 0:
        seed_demo_knowledge()
    count = collection.count()
    if count == 0:
        return []
    result = collection.query(
        query_embeddings=_embed([query]),
        n_results=max(1, min(int(n_results), count, 8)),
        include=["documents", "metadatas", "distances"],
    )
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    found: list[dict[str, Any]] = []
    for text, metadata, distance in zip(documents, metadatas, distances):
        found.append({
            "text": text,
            "source": metadata.get("source", "Unknown document"),
            "page": metadata.get("page"),
            "source_type": metadata.get("source_type", "uploaded-document"),
            "is_demo": bool(metadata.get("is_demo", False)),
            "distance": round(float(distance), 4) if distance is not None else None,
        })
    return found


def list_sources() -> list[dict[str, Any]]:
    collection = get_collection()
    if collection.count() == 0:
        seed_demo_knowledge()
    rows = collection.get(include=["metadatas"])
    grouped: dict[str, dict[str, Any]] = {}
    for metadata in rows.get("metadatas") or []:
        source = metadata.get("source", "Unknown document")
        record = grouped.setdefault(source, {
            "source": source,
            "source_type": metadata.get("source_type", "uploaded-document"),
            "is_demo": bool(metadata.get("is_demo", False)),
            "chunks": 0,
        })
        record["chunks"] += 1
    return sorted(grouped.values(), key=lambda item: (not item["is_demo"], item["source"].lower()))
