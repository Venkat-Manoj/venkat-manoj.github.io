"""Deterministic retrieval, citation, refusal, and faithfulness evaluation metrics."""
from __future__ import annotations

import math
import re
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")


def recall_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Fraction of expected supporting documents present in the top-K retrieved results."""
    if not expected_doc_ids:
        return 0.0
    top_k = set(retrieved_doc_ids[:k])
    hits = sum(1 for doc_id in expected_doc_ids if doc_id in top_k)
    return hits / len(expected_doc_ids)


def hit_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """1.0 if at least one expected document is in the top-K, else 0.0."""
    if not expected_doc_ids:
        return 0.0
    top_k = set(retrieved_doc_ids[:k])
    return 1.0 if any(doc_id in top_k for doc_id in expected_doc_ids) else 0.0


def reciprocal_rank(retrieved_doc_ids: list[str], expected_doc_ids: list[str]) -> float:
    """1 / rank of the first relevant document in retrieved_doc_ids, else 0.0."""
    expected = set(expected_doc_ids)
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in expected:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], expected_doc_ids: list[str], k: int) -> float:
    """Binary-relevance nDCG@K computed on deduplicated ranked document IDs."""
    if not expected_doc_ids:
        return 0.0
    expected = set(expected_doc_ids)
    seen: set[str] = set()
    deduped: list[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            deduped.append(doc_id)
        if len(deduped) >= k:
            break

    dcg = 0.0
    for idx, doc_id in enumerate(deduped, start=1):
        rel = 1.0 if doc_id in expected else 0.0
        if rel > 0:
            dcg += rel / math.log2(idx + 1)

    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def citation_precision_recall(
    cited_doc_ids: list[str],
    expected_doc_ids: list[str],
) -> tuple[float, float]:
    """Precision and recall of cited document IDs against expected gold documents."""
    cited = set(cited_doc_ids)
    expected = set(expected_doc_ids)
    if not cited and not expected:
        return 1.0, 1.0
    if not cited:
        return 0.0, 0.0
    if not expected:
        return 0.0, 0.0
    tp = len(cited & expected)
    precision = tp / len(cited)
    recall = tp / len(expected)
    return precision, recall


def lexical_faithfulness_overlap(answer: str, supporting_texts: list[str]) -> float:
    """Deterministic lexical grounding ratio (answer content tokens supported by evidence).

    Note: This is a deterministic surface-overlap proxy, NOT a semantic entailment proof
    or substitute for expert human legal review.
    """
    stop = {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "may", "can", "not", "into", "when", "such", "than", "also", "other", "should",
        "about", "which", "your", "have", "has", "been", "only", "used", "using",
        "page", "practice", "guide", "document", "data", "educational", "reference",
        "tool", "legal", "advice", "verify", "requirements", "official", "sources",
    }
    ans_tokens = [t for t in TOKEN_RE.findall((answer or "").lower()) if len(t) > 2 and t not in stop]
    if not ans_tokens:
        return 0.0
    ev_tokens = set(TOKEN_RE.findall(" ".join(supporting_texts).lower()))
    supported = sum(1 for t in ans_tokens if t in ev_tokens)
    return supported / len(ans_tokens)


def summarize_mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
