"""Modular retrieval pipeline: Dense (Chroma cosine), BM25 lexical, Hybrid RRF, and optional Cross-Encoder reranking."""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import os
import re
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
DEFAULT_RRF_K = 60
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_reranker_model_name(model_name: str | None = None) -> str:
    """Resolve configured Cross-Encoder model identifier."""
    return (model_name or os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)).strip()


def get_reranker_metadata(model_name: str | None = None) -> dict[str, Any]:
    """Return runtime package version and configured Cross-Encoder model name."""
    st_version = None
    try:
        import sentence_transformers
        st_version = getattr(sentence_transformers, "__version__", None)
    except Exception:
        st_version = None
    return {
        "model": get_reranker_model_name(model_name),
        "sentence_transformers_version": st_version,
    }


def tokenize(text: str) -> list[str]:
    """Tokenize text preserving hyphenated identifiers and acronyms."""
    return TOKEN_RE.findall((text or "").lower())


class BM25Index:
    """Lightweight Okapi BM25 lexical scorer over indexed chunks."""

    def __init__(self, records: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.records = records
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(f"{r.get('source', '')} {r.get('text', '')}") for r in records]
        self.doc_freqs = Counter()
        for tokens in self.doc_tokens:
            for term in set(tokens):
                self.doc_freqs[term] += 1
        self.num_docs = len(records)
        self.avgdl = (sum(len(t) for t in self.doc_tokens) / self.num_docs) if self.num_docs else 1.0
        self.term_counts = [Counter(tokens) for tokens in self.doc_tokens]

    def score_all(self, query: str) -> list[float]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.num_docs:
            return [0.0] * self.num_docs
        scores: list[float] = []
        for idx, counts in enumerate(self.term_counts):
            doc_len = len(self.doc_tokens[idx]) or 1
            total = 0.0
            for term in q_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                df = self.doc_freqs.get(term, 0)
                idf = math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
                total += idf * ((tf * (self.k1 + 1.0)) / denom)
            scores.append(total)
        return scores

    def search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        scores = self.score_all(query)
        ranked = sorted(
            ((idx, score) for idx, score in enumerate(scores) if score > 0.0),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]
        results: list[dict[str, Any]] = []
        for rank, (idx, score) in enumerate(ranked, start=1):
            rec = self.records[idx]
            results.append({
                **rec,
                "bm25_score": round(float(score), 4),
                "bm25_rank": rank,
            })
        return results


@lru_cache(maxsize=1)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder
    try:
        return CrossEncoder(model_name, local_files_only=True)
    except Exception:
        if os.getenv("ALLOW_RERANKER_DOWNLOAD", "false").strip().lower() == "true":
            return CrossEncoder(model_name)
        raise


def rerank_with_cross_encoder(
    query: str,
    candidates: list[dict[str, Any]],
    model_name: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Optionally rerank candidates with a CrossEncoder; safely fall back if unavailable."""
    if not candidates:
        return candidates, False
    name = get_reranker_model_name(model_name)
    try:
        encoder = _load_cross_encoder(name)
        pairs = [(query, item.get("text", "")) for item in candidates]
        scores = encoder.predict(pairs, batch_size=32)
        rescored = []
        for item, score in zip(candidates, scores):
            rescored.append({**item, "rerank_score": round(float(score), 4)})
        rescored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return rescored, True
    except Exception:
        return candidates, False


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    bm25_results: list[dict[str, Any]],
    *,
    k: int = DEFAULT_RRF_K,
    top_n: int = 4,
) -> list[dict[str, Any]]:
    """Fuse dense and BM25 rankings via Reciprocal Rank Fusion preserving metadata."""
    merged: dict[str, dict[str, Any]] = {}

    def key_for(item: dict[str, Any]) -> str:
        if item.get("chunk_id"):
            return str(item["chunk_id"])
        return f"{item.get('doc_id', '')}|{item.get('source', '')}|{item.get('page', '')}|{item.get('text', '')[:80]}"

    for rank, item in enumerate(dense_results, start=1):
        key = key_for(item)
        entry = merged.setdefault(key, {**item, "rrf_score": 0.0, "dense_rank": rank})
        entry["dense_rank"] = rank
        if item.get("distance") is not None:
            entry["distance"] = item["distance"]
        entry["rrf_score"] += 1.0 / (k + rank)

    for rank, item in enumerate(bm25_results, start=1):
        key = key_for(item)
        entry = merged.setdefault(key, {**item, "rrf_score": 0.0, "bm25_rank": rank})
        entry["bm25_rank"] = rank
        if item.get("bm25_score") is not None:
            entry["bm25_score"] = item["bm25_score"]
        entry["rrf_score"] += 1.0 / (k + rank)

    fused = sorted(
        merged.values(),
        key=lambda item: (item["rrf_score"], -(item.get("distance") if item.get("distance") is not None else 2.0)),
        reverse=True,
    )
    for item in fused:
        item["rrf_score"] = round(float(item["rrf_score"]), 6)
    return fused[:top_n]
