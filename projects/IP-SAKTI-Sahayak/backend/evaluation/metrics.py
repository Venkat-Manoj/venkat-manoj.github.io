"""Deterministic retrieval, citation, refusal, and lexical grounding metrics."""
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


def deduplicated_doc_page_pairs(results: list[dict[str, Any]]) -> list[tuple[str, int]]:
    """Deduplicate retrieved (doc_id, page) pairs in rank order."""
    seen: set[tuple[str, int]] = set()
    ordered: list[tuple[str, int]] = []
    for item in results:
        doc_id = str(item.get("doc_id") or "")
        page = item.get("page")
        if doc_id and page is not None:
            pair = (doc_id, int(page))
            if pair not in seen:
                seen.add(pair)
                ordered.append(pair)
    return ordered


def pair_recall_at_k(
    retrieved_pairs: list[tuple[str, int]],
    expected_pairs: list[tuple[str, int]],
    k: int,
) -> float:
    """Fraction of expected (doc_id, page) pairs retrieved within top-K results."""
    if not expected_pairs:
        return 0.0
    top_k = set(retrieved_pairs[:k])
    hits = sum(1 for pair in expected_pairs if pair in top_k)
    return hits / len(expected_pairs)


def pair_reciprocal_rank(
    retrieved_pairs: list[tuple[str, int]],
    expected_pairs: list[tuple[str, int]],
) -> float:
    """1 / rank of first expected (doc_id, page) pair in retrieved_pairs."""
    expected = set(expected_pairs)
    for rank, pair in enumerate(retrieved_pairs, start=1):
        if pair in expected:
            return 1.0 / rank
    return 0.0


def pair_ndcg_at_k(
    retrieved_pairs: list[tuple[str, int]],
    expected_pairs: list[tuple[str, int]],
    k: int,
) -> float:
    """Binary-relevance nDCG@K computed on deduplicated (doc_id, page) pairs."""
    if not expected_pairs:
        return 0.0
    expected = set(expected_pairs)
    dcg = 0.0
    for idx, pair in enumerate(retrieved_pairs[:k], start=1):
        if pair in expected:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def refusal_confusion_metrics(records: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Compute binary acceptance vs refusal confusion matrix & breakdown at a distance threshold."""
    tp = fp = tn = fn = 0
    oos_total = oos_refused = 0
    ie_total = ie_refused = 0

    for rec in records:
        accepted = rec["best_distance"] is not None and float(rec["best_distance"]) <= threshold
        should_answer = bool(rec.get("should_answer", rec.get("answerable")))
        if should_answer:
            if accepted:
                tp += 1
            else:
                fn += 1
        else:
            refused = not accepted
            if refused:
                tn += 1
            else:
                fp += 1
            utype = rec.get("unanswerable_type") or rec.get("category")
            if utype == "out_of_scope":
                oos_total += 1
                oos_refused += int(refused)
            elif utype == "insufficient_evidence":
                ie_total += 1
                ie_refused += int(refused)

    pos_total = tp + fn
    neg_total = tn + fp
    recall = (tp / pos_total) if pos_total else 0.0
    false_refusal_rate = (fn / pos_total) if pos_total else 0.0
    specificity = (tn / neg_total) if neg_total else 0.0
    false_acceptance_rate = (fp / neg_total) if neg_total else 0.0
    precision = (tp / (tp + fp)) if (tp + fp) else 0.0
    balanced_accuracy = (recall + specificity) / 2.0

    return {
        "threshold": round(float(threshold), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "answerable_total": pos_total,
        "unanswerable_total": neg_total,
        "answerable_pass_rate": round(recall, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "refusal_rate": round(specificity, 4),
        "false_acceptance_rate": round(false_acceptance_rate, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "out_of_scope_total": oos_total,
        "out_of_scope_refusal_rate": round((oos_refused / oos_total), 4) if oos_total else None,
        "insufficient_evidence_total": ie_total,
        "insufficient_evidence_refusal_rate": round((ie_refused / ie_total), 4) if ie_total else None,
    }


def lexical_grounding_overlap(answer: str, supporting_texts: list[str]) -> float:
    """Heuristic token-overlap proxy between answer prose and supporting passages.

    Explicitly NOT a factual faithfulness metric or semantic entailment proof;
    pair this with claim-level citation verification and human claim review.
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


def verify_split_integrity(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify zero page-anchor or passage-group leakage across dev/val/test splits."""
    pages_by_split: dict[str, set[tuple[str, int]]] = {"dev": set(), "val": set(), "test": set()}
    groups_by_split: dict[str, set[str]] = {"dev": set(), "val": set(), "test": set()}
    for item in items:
        sp = item.get("split")
        if sp not in pages_by_split:
            continue
        if item.get("passage_group"):
            groups_by_split[sp].add(str(item["passage_group"]))
        for anchor in item.get("gold_anchors") or []:
            pages_by_split[sp].add((str(anchor["doc_id"]), int(anchor["page"])))

    page_overlaps = {
        "dev_val": sorted(list(pages_by_split["dev"] & pages_by_split["val"])),
        "dev_test": sorted(list(pages_by_split["dev"] & pages_by_split["test"])),
        "val_test": sorted(list(pages_by_split["val"] & pages_by_split["test"])),
    }
    group_overlaps = {
        "dev_val": sorted(list(groups_by_split["dev"] & groups_by_split["val"])),
        "dev_test": sorted(list(groups_by_split["dev"] & groups_by_split["test"])),
        "val_test": sorted(list(groups_by_split["val"] & groups_by_split["test"])),
    }
    leak_free = all(len(v) == 0 for v in page_overlaps.values()) and all(
        len(v) == 0 for v in group_overlaps.values()
    )
    return {
        "leak_free": leak_free,
        "page_overlaps": page_overlaps,
        "group_overlaps": group_overlaps,
    }


def summarize_mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0
