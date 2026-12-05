"""Offline integrity and page-level metric regression tests."""
from __future__ import annotations

import json
from pathlib import Path
import re

from evaluation.baselines import EvalConfig
from evaluation.evaluate_retrieval import _evaluate_split_against_collection
from evaluation.metrics import verify_split_integrity
import evaluation.evaluate_retrieval as evaluate_retrieval


BACKEND = Path(__file__).resolve().parents[1]
DATASET_PATH = BACKEND / "evaluation" / "dataset_official.json"


def test_official_dataset_has_consistent_gold_pages_and_disjoint_splits():
    payload = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    items = payload["items"]
    counts = {split: sum(item["split"] == split for item in items) for split in ("dev", "val", "test")}

    assert len(items) == 78
    assert counts == {"dev": 14, "val": 24, "test": 40}
    assert len({item["id"] for item in items}) == len(items)
    normalized_questions = {
        re.sub(r"\s+", " ", item["question"].strip().casefold()) for item in items
    }
    assert len(normalized_questions) == len(items)
    assert verify_split_integrity(items)["leak_free"] is True

    for item in items:
        assert item["answerable"] is item["should_answer"]
        anchors = item["gold_anchors"]
        if item["answerable"]:
            assert anchors
            assert sorted({anchor["doc_id"] for anchor in anchors}) == sorted(item["expected_doc_ids"])
            assert sorted({anchor["page"] for anchor in anchors}) == sorted(item["expected_pages"])
            assert all(anchor["source"] and anchor["snippet"] and anchor["page"] > 0 for anchor in anchors)
        else:
            assert item["unanswerable_type"] in {"out_of_scope", "insufficient_evidence"}
            assert not anchors and not item["expected_doc_ids"] and not item["expected_pages"]


def test_official_evaluator_reports_per_query_page_recall_at_three(monkeypatch):
    candidates = [
        {"doc_id": "d2", "page": 2, "source": "Act", "text": "irrelevant"},
        {"doc_id": "d3", "page": 3, "source": "Act", "text": "irrelevant"},
        {"doc_id": "d1", "page": 9, "source": "Act", "text": "gold page"},
        {"doc_id": "d4", "page": 4, "source": "Act", "text": "irrelevant"},
        {"doc_id": "d5", "page": 5, "source": "Act", "text": "irrelevant"},
    ]
    monkeypatch.setattr(
        evaluate_retrieval,
        "retrieve_with_relevance",
        lambda *args, **kwargs: {
            "candidates": candidates,
            "best_distance": 0.2,
            "sufficient_evidence": True,
            "reranked": False,
        },
    )
    config = EvalConfig(name="test", mode="dense", chunk_size=100, overlap=10)
    rows, metrics, reranker_used, _ = _evaluate_split_against_collection(
        config,
        [{
            "id": "q1",
            "split": "test",
            "category": "test",
            "query_style": "test",
            "question": "question",
            "answerable": True,
            "expected_doc_ids": ["d1"],
            "gold_anchors": [{"doc_id": "d1", "page": 9}],
        }],
        collection=object(),
        threshold=0.5,
    )

    assert reranker_used is False
    assert rows[0]["page_recall_at_1"] == 0.0
    assert rows[0]["page_recall_at_3"] == 1.0
    assert rows[0]["page_recall_at_5"] == 1.0
    assert metrics["page_recall_at_3"] == 1.0
