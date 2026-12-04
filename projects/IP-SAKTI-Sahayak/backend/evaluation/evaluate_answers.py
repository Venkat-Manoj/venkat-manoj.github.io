"""End-to-end answer evaluation: citation precision/recall, refusal accuracy, and lexical grounding."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import chromadb

from app.agent import run_ip_sakti_agent
from app.knowledge import retrieve_with_relevance, seed_demo_knowledge
from evaluation.metrics import citation_precision_recall, lexical_faithfulness_overlap, summarize_mean

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "dataset.json"
REPORTS_DIR = EVAL_DIR / "reports"


def evaluate_answers(*, use_live_groq: bool = False, threshold: float = 0.72, mode: str = "hybrid") -> dict[str, Any]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    original_key = os.environ.get("GROQ_API_KEY")
    if not use_live_groq:
        os.environ["GROQ_API_KEY"] = ""

    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
            client = chromadb.PersistentClient(path=tmp_dir)
            collection = client.get_or_create_collection(name="eval_answers", metadata={"hnsw:space": "cosine"})
            seed_demo_knowledge(collection)

            def search_fn(query: str, n_results: int = 4) -> list[dict[str, Any]]:
                return retrieve_with_relevance(
                    query,
                    n_results=n_results,
                    mode=mode,
                    relevance_threshold=threshold,
                    use_reranker=False,
                    collection=collection,
                )["results"]

            precisions: list[float] = []
            recalls: list[float] = []
            faithfulness_scores: list[float] = []
            refusals: list[float] = []
            verification_passes: list[float] = []
            details: list[dict[str, Any]] = []

            for row in dataset:
                response = run_ip_sakti_agent(row["question"], search_fn)
                citations = response.get("citations") or []
                verif = response.get("citation_verification") or {}
                cited_eids = set(verif.get("cited_ids") or [])
                if response.get("mode") == "groq-rag-tool-calling" and cited_eids:
                    cited_items = [c for c in citations if c.get("evidence_id") in cited_eids]
                else:
                    cited_items = citations
                cited_doc_ids = [str(c.get("doc_id")) for c in cited_items if c.get("doc_id")]
                verification_passes.append(1.0 if verif.get("valid") else 0.0)

                if row["answerable"]:
                    p, r = citation_precision_recall(cited_doc_ids, row["expected_doc_ids"])
                    precisions.append(p)
                    recalls.append(r)
                    overlap = lexical_faithfulness_overlap(
                        response.get("answer", ""),
                        [str(c.get("text", "")) for c in citations],
                    )
                    faithfulness_scores.append(overlap)
                else:
                    refused = response.get("mode") == "insufficient-evidence"
                    refusals.append(1.0 if refused else 0.0)

                details.append({
                    "id": row["id"],
                    "category": row["category"],
                    "answerable": row["answerable"],
                    "mode": response.get("mode"),
                    "cited_doc_ids": cited_doc_ids,
                    "citation_verification": verif,
                })
    finally:
        if original_key is None:
            os.environ.pop("GROQ_API_KEY", None)
        else:
            os.environ["GROQ_API_KEY"] = original_key

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "live_groq_used": use_live_groq,
        "retrieval_mode": mode,
        "threshold": threshold,
        "dataset_count": len(dataset),
        "metrics": {
            "citation_precision": summarize_mean(precisions),
            "citation_recall": summarize_mean(recalls),
            "deterministic_lexical_faithfulness": summarize_mean(faithfulness_scores),
            "refusal_accuracy": summarize_mean(refusals),
            "citation_verification_pass_rate": summarize_mean(verification_passes),
        },
        "details": details,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "answer_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_lines = [
        "# IP-SAKTI Sahayak — Answer & Citation Evaluation Report",
        "",
        f"- **Generated (UTC):** {summary['generated_at']}",
        f"- **Execution Mode:** {'Live Groq + RAG' if use_live_groq else 'Deterministic Retrieval-Only Baseline (CI-safe)'}",
        f"- **Retrieval Mode / Threshold:** `{mode}` / `{threshold}`",
        "",
        "| Metric | Measured Score | Evaluation Method |",
        "|---|---:|---|",
        f"| Citation Precision | {summary['metrics']['citation_precision']:.4f} | Deterministic (cited doc IDs vs gold doc IDs) |",
        f"| Citation Recall | {summary['metrics']['citation_recall']:.4f} | Deterministic (gold doc IDs covered by citations) |",
        f"| Refusal Accuracy (Unanswerable) | {summary['metrics']['refusal_accuracy']:.4f} | Deterministic (`mode == insufficient-evidence`) |",
        f"| Citation Verification Pass Rate | {summary['metrics']['citation_verification_pass_rate']:.4f} | Deterministic programmatic verifier |",
        f"| Lexical Grounding Overlap | {summary['metrics']['deterministic_lexical_faithfulness']:.4f} | Deterministic token overlap proxy (not human/legal judgement) |",
    ]
    (REPORTS_DIR / "answer_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate IP-SAKTI Sahayak end-to-end answers and citations.")
    parser.add_argument("--live-groq", action="store_true", help="Use configured GROQ_API_KEY instead of deterministic offline mode.")
    parser.add_argument("--threshold", type=float, default=0.72)
    parser.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    args = parser.parse_args()
    res = evaluate_answers(use_live_groq=args.live_groq, threshold=args.threshold, mode=args.mode)
    print(json.dumps(res["metrics"], indent=2))
