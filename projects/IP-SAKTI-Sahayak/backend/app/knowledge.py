"""Persistent RAG index with SHA-256 fingerprinting, modular retrieval, and explicit provenance.

The bundled six-entry corpus is demonstration/practice text from the supplied notebook,
not authoritative legal or regulatory material. Upload trusted source documents before relying
on retrieval for domain research.
"""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any

from .retrieval import (
    BM25Index,
    get_reranker_model_name,
    reciprocal_rank_fusion,
    rerank_with_cross_encoder,
)

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("IP_SAKTI_DATA_DIR", str(BASE_DIR / "data")))
CHROMA_DIR = DATA_DIR / "chroma"
COLLECTION_NAME = "ip_sakti_knowledge"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_RELEVANCE_THRESHOLD = 0.45

DEMO_KNOWLEDGE = [
    {
        "doc_id": "demo_ayurveda_ip",
        "text": "Intellectual Property protection for Ayurveda innovations can involve different IP categories depending on the nature of the innovation. Potential categories include patents, trademarks, geographical indications, copyrights, industrial designs and trade secrets.",
        "source": "Ayurveda IP Practice Guide",
        "page": 1,
    },
    {
        "doc_id": "demo_patent_guidance",
        "text": "A patent generally concerns an invention that satisfies the applicable legal requirements for patentability. When an Ayurveda-related innovation involves a new technical process, formulation-related technology or other potentially patentable subject matter, the applicant should first evaluate the applicable patent requirements and exclusions.",
        "source": "Patent Guidance Practice Document",
        "page": 2,
    },
    {
        "doc_id": "demo_traditional_knowledge",
        "text": "Traditional knowledge can create challenges for intellectual property protection because existing traditional knowledge may affect novelty and prior-art analysis. Traditional Knowledge Digital Library (TKDL) information can be relevant when investigating whether Ayurveda knowledge has already been documented.",
        "source": "Traditional Knowledge Practice Guide",
        "page": 3,
    },
    {
        "doc_id": "demo_abs_guidance",
        "text": "Access and Benefit Sharing (ABS) may become relevant when biological resources or associated traditional knowledge are accessed. Compliance requirements depend on the applicable legal framework, the nature of the resource, and the purpose of access or commercialisation.",
        "source": "ABS Practice Guide",
        "page": 4,
    },
    {
        "doc_id": "demo_trademark_guidance",
        "text": "Trademark protection is generally concerned with signs that distinguish the goods or services of one entity from those of others. An Ayurveda business may consider trademark protection for a brand name, logo or other distinctive identifier, subject to applicable law.",
        "source": "Trademark Practice Guide",
        "page": 5,
    },
    {
        "doc_id": "demo_regulatory_guidance",
        "text": "Regulatory classification of an Ayurveda product should not automatically be treated as an intellectual property question. Product classification, licensing, manufacturing requirements and IP protection are separate but potentially connected regulatory considerations.",
        "source": "Ayurveda Regulatory Practice Guide",
        "page": 6,
    },
]


def sanitize_filename(filename: str | None, fallback: str = "upload.pdf") -> str:
    """Sanitize uploaded filenames across Windows and POSIX path styles."""
    raw_name = (filename or "").strip()
    if not raw_name:
        return fallback
    # Extract basename under both Windows and POSIX separators.
    win_name = PureWindowsPath(raw_name).name
    posix_name = PurePosixPath(win_name).name
    cleaned = re.sub(r"[\x00-\x1f\x7f<>:\"/\\|?*]+", "_", posix_name).strip(". ")
    if not cleaned:
        return fallback
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:160]


def compute_file_sha256(raw: bytes) -> str:
    """Compute SHA-256 hex digest of raw document bytes."""
    return hashlib.sha256(raw).hexdigest()


def make_doc_id(doc_hash: str) -> str:
    """Create a deterministic document identifier from its SHA-256 digest."""
    return f"doc_{doc_hash[:16]}"


def make_chunk_id(doc_id: str, page: int, chunk_index: int) -> str:
    """Create a stable, deterministic chunk identifier."""
    return f"{doc_id}_p{int(page)}_c{int(chunk_index)}"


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
    vectors = get_embedding_model().encode(texts, batch_size=64, normalize_embeddings=True)
    return vectors.tolist()


_COLLECTION_SNAPSHOTS: dict[int, dict[str, Any]] = {}


def _invalidate_snapshot(col) -> None:
    if col is not None:
        _COLLECTION_SNAPSHOTS.pop(id(col), None)


def get_relevance_threshold() -> float:
    raw = os.getenv("RELEVANCE_DISTANCE_THRESHOLD", str(DEFAULT_RELEVANCE_THRESHOLD)).strip()
    try:
        value = float(raw)
        return max(0.05, min(value, 1.95))
    except ValueError:
        return DEFAULT_RELEVANCE_THRESHOLD


def get_retrieval_mode() -> str:
    mode = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
    return mode if mode in {"dense", "bm25", "hybrid"} else "hybrid"


def find_document_by_hash(doc_hash: str, collection=None) -> dict[str, Any] | None:
    """Return summary metadata if a document with this SHA-256 hash is already indexed."""
    col = collection or get_collection()
    rows = col.get(where={"doc_hash": doc_hash}, include=["metadatas"])
    metas = rows.get("metadatas") or []
    if not metas:
        return None
    first = metas[0]
    pages = sorted({int(m["page"]) for m in metas if m.get("page") is not None})
    return {
        "doc_id": first.get("doc_id"),
        "doc_hash": doc_hash,
        "source": first.get("source"),
        "chunks": len(metas),
        "pages": pages,
        "ingested_at": first.get("ingested_at"),
    }


def delete_source(doc_id: str, collection=None) -> int:
    """Delete all chunks belonging to doc_id without modifying any other documents."""
    doc_id = (doc_id or "").strip()
    if not doc_id:
        raise ValueError("Document ID is required.")
    col = collection or get_collection()
    existing = col.get(where={"doc_id": doc_id}, include=[])
    ids = existing.get("ids") or []
    if not ids:
        raise LookupError(f"No indexed document found with ID '{doc_id}'.")
    col.delete(where={"doc_id": doc_id})
    _invalidate_snapshot(col)
    return len(ids)


def ingest_chunks(
    chunks: list[str],
    metadatas: list[dict[str, Any]],
    *,
    doc_id: str | None = None,
    replace_existing: bool = False,
    collection=None,
) -> int:
    if not chunks:
        return 0
    if len(chunks) != len(metadatas):
        raise ValueError("Every text chunk must have matching metadata.")
    col = collection or get_collection()
    if replace_existing and doc_id:
        existing = col.get(where={"doc_id": doc_id}, include=[])
        if existing.get("ids"):
            col.delete(where={"doc_id": doc_id})

    ids: list[str] = []
    for index, meta in enumerate(metadatas, start=1):
        resolved_doc_id = meta.get("doc_id") or doc_id or "doc_unknown"
        page = int(meta.get("page") or 1)
        chunk_idx = int(meta.get("chunk") or index)
        ids.append(make_chunk_id(resolved_doc_id, page, chunk_idx))
    col.upsert(ids=ids, documents=chunks, embeddings=_embed(chunks), metadatas=metadatas)
    _invalidate_snapshot(col)
    return len(chunks)


def seed_demo_knowledge(collection=None, *, chunk_size: int = 1100, overlap: int = 160) -> int:
    col = collection or get_collection()
    if col.count() > 0:
        return 0
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []
    for item in DEMO_KNOWLEDGE:
        parts = chunk_text(item["text"], chunk_size=chunk_size, overlap=overlap)
        for chunk_idx, part in enumerate(parts, start=1):
            documents.append(part)
            metadatas.append({
                "doc_id": item["doc_id"],
                "doc_hash": f"practice_{item['doc_id']}",
                "source": item["source"],
                "page": int(item["page"]),
                "chunk": int(chunk_idx),
                "source_type": "practice-example",
                "reliability": "unverified-demo-data",
                "is_demo": True,
                "ingested_at": "bundled-starter-corpus",
            })
            ids.append(make_chunk_id(item["doc_id"], int(item["page"]), chunk_idx))
    col.upsert(ids=ids, documents=documents, embeddings=_embed(documents), metadatas=metadatas)
    _invalidate_snapshot(col)
    return len(documents)


def _format_record(
    chunk_id: str,
    text: str,
    metadata: dict[str, Any],
    distance: float | None = None,
) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": metadata.get("doc_id", "unknown"),
        "text": text,
        "source": metadata.get("source", "Unknown document"),
        "page": metadata.get("page"),
        "chunk": metadata.get("chunk"),
        "source_type": metadata.get("source_type", "uploaded-document"),
        "is_demo": bool(metadata.get("is_demo", False)),
        "distance": round(float(distance), 4) if distance is not None else None,
    }


def _get_or_build_snapshot(col) -> dict[str, Any] | None:
    """Cache normalized embeddings and BM25 index per untouched Chroma collection."""
    count = col.count()
    if count == 0:
        _invalidate_snapshot(col)
        return None
    col_key = id(col)
    col_name = getattr(col, "name", str(col_key))
    cached = _COLLECTION_SNAPSHOTS.get(col_key)
    if cached and cached["count"] == count and cached["name"] == col_name:
        return cached

    got = col.get(include=["documents", "metadatas", "embeddings"])
    embeddings = got.get("embeddings")
    if embeddings is None or len(embeddings) == 0:
        return None

    import numpy as np

    ids = got.get("ids") or []
    docs = got.get("documents") or []
    metas = got.get("metadatas") or []
    mat = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit_mat = mat / norms
    base_records = [_format_record(cid, text, meta or {}, None) for cid, text, meta in zip(ids, docs, metas)]
    bm25 = BM25Index(base_records)
    snap = {
        "name": col_name,
        "count": count,
        "unit_mat": unit_mat,
        "base_records": base_records,
        "bm25": bm25,
    }
    _COLLECTION_SNAPSHOTS[col_key] = snap
    return snap


def _all_records_with_query_distances(
    query: str,
    col,
) -> tuple[list[dict[str, Any]], dict[str, float], BM25Index | None]:
    """Fetch all indexed records and compute exact cosine distances for the query."""
    count = col.count()
    if count == 0:
        return [], {}, None
    query_vec = _embed([query])
    records: list[dict[str, Any]] = []
    dist_map: dict[str, float] = {}

    snap = _get_or_build_snapshot(col)
    if snap is not None:
        import numpy as np

        q = np.asarray(query_vec[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q)) or 1.0
        q_unit = q / q_norm
        sims = np.clip(snap["unit_mat"] @ q_unit, -1.0, 1.0)
        dists = 1.0 - sims
        for base, dist in zip(snap["base_records"], dists):
            d_val = round(float(dist), 4)
            dist_map[base["chunk_id"]] = d_val
            records.append({**base, "distance": d_val})
        records.sort(key=lambda item: item["distance"] if item.get("distance") is not None else 2.0)
        return records, dist_map, snap["bm25"]

    # Fallback for test mock collections that only implement .query()
    res = col.query(
        query_embeddings=query_vec,
        n_results=count,
        include=["documents", "metadatas", "distances"],
    )
    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]
    for cid, text, meta, dist in zip(ids, docs, metas, dists):
        d_val = round(float(dist), 4) if dist is not None else None
        if d_val is not None:
            dist_map[cid] = d_val
        records.append(_format_record(cid, text, meta or {}, d_val))
    return records, dist_map, None


def retrieve_with_relevance(
    query: str,
    *,
    n_results: int = 4,
    mode: str | None = None,
    relevance_threshold: float | None = None,
    use_reranker: bool | None = None,
    collection=None,
) -> dict[str, Any]:
    """Retrieve ranked chunks and enforce calibrated cosine-distance relevance filtering."""
    query = (query or "").strip()
    resolved_mode = (mode or get_retrieval_mode()).lower()
    threshold = get_relevance_threshold() if relevance_threshold is None else float(relevance_threshold)
    rerank_enabled = (
        os.getenv("ENABLE_RERANKER", "false").strip().lower() == "true"
        if use_reranker is None
        else bool(use_reranker)
    )

    if not query:
        return {
            "results": [],
            "candidates": [],
            "sufficient_evidence": False,
            "best_distance": None,
            "threshold": threshold,
            "retrieval_mode": resolved_mode,
            "reranked": False,
            "reranker_model": None,
            "filtered_out_count": 0,
        }

    col = collection or get_collection()
    if col.count() == 0:
        seed_demo_knowledge(col)
    count = col.count()
    if count == 0:
        return {
            "results": [],
            "candidates": [],
            "sufficient_evidence": False,
            "best_distance": None,
            "threshold": threshold,
            "retrieval_mode": resolved_mode,
            "reranked": False,
            "reranker_model": None,
            "filtered_out_count": 0,
        }

    top_k = max(1, min(int(n_results), count, 20))
    pool_k = min(count, max(top_k * 2, 12)) if (rerank_enabled or resolved_mode == "hybrid") else top_k
    dense_records, dist_map, cached_bm25 = _all_records_with_query_distances(query, col)
    dense_top = dense_records[:pool_k]

    if resolved_mode == "dense":
        candidates = dense_top
    elif resolved_mode == "bm25":
        bm25 = cached_bm25 or BM25Index(dense_records)
        bm25_hits = bm25.search(query, top_k=pool_k)
        # Keep exact dense cosine distance attached for uniform threshold checking.
        candidates = [
            {**hit, "distance": dist_map.get(hit["chunk_id"], hit.get("distance"))}
            for hit in bm25_hits
        ]
    else:
        bm25 = cached_bm25 or BM25Index(dense_records)
        bm25_hits = [
            {**hit, "distance": dist_map.get(hit["chunk_id"], hit.get("distance"))}
            for hit in bm25.search(query, top_k=pool_k)
        ]
        candidates = reciprocal_rank_fusion(dense_top, bm25_hits, top_n=pool_k)

    reranked = False
    reranker_model = None
    if rerank_enabled and candidates:
        candidates, reranked = rerank_with_cross_encoder(query, candidates)
        if reranked:
            reranker_model = get_reranker_model_name()

    candidates = candidates[:top_k]

    distances = [c["distance"] for c in candidates if isinstance(c.get("distance"), (int, float))]
    best_distance = min(distances) if distances else None

    qualified = [
        item for item in candidates
        if (item.get("distance") is not None and float(item["distance"]) <= threshold)
        or (item.get("distance") is None and not dist_map)
    ]
    filtered_out = len(candidates) - len(qualified)
    return {
        "results": qualified,
        "candidates": candidates,
        "sufficient_evidence": len(qualified) > 0,
        "best_distance": best_distance,
        "threshold": threshold,
        "retrieval_mode": resolved_mode,
        "reranked": reranked,
        "reranker_model": reranker_model,
        "filtered_out_count": filtered_out,
    }


def search_knowledge(
    query: str,
    n_results: int = 4,
    *,
    mode: str | None = None,
    relevance_threshold: float | None = None,
    use_reranker: bool | None = None,
    collection=None,
) -> list[dict[str, Any]]:
    """Return relevance-filtered chunks for the query (empty list when below threshold)."""
    return retrieve_with_relevance(
        query,
        n_results=n_results,
        mode=mode,
        relevance_threshold=relevance_threshold,
        use_reranker=use_reranker,
        collection=collection,
    )["results"]


def list_sources(collection=None) -> list[dict[str, Any]]:
    col = collection or get_collection()
    if col.count() == 0:
        seed_demo_knowledge(col)
    rows = col.get(include=["metadatas"])
    grouped: dict[str, dict[str, Any]] = {}
    for metadata in rows.get("metadatas") or []:
        doc_id = metadata.get("doc_id") or metadata.get("source", "Unknown document")
        source = metadata.get("source", "Unknown document")
        record = grouped.setdefault(doc_id, {
            "doc_id": doc_id,
            "doc_hash": metadata.get("doc_hash"),
            "source": source,
            "source_type": metadata.get("source_type", "uploaded-document"),
            "is_demo": bool(metadata.get("is_demo", False)),
            "chunks": 0,
            "pages": set(),
            "ingested_at": metadata.get("ingested_at"),
        })
        record["chunks"] += 1
        if metadata.get("page") is not None:
            record["pages"].add(int(metadata["page"]))
    result = []
    for item in grouped.values():
        result.append({
            **item,
            "pages": sorted(item["pages"]),
        })
    return sorted(result, key=lambda item: (not item["is_demo"], item["source"].lower()))
