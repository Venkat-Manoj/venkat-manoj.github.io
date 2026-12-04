"""Run deterministic retrieval benchmark and relevance-threshold calibration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import chromadb

from app.knowledge import EMBEDDING_MODEL, retrieve_with_relevance, seed_demo_knowledge
from evaluation.baselines import BASELINE_CONFIGS, EvalConfig
from evaluation.metrics import (
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_mean,
)

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "dataset.json"
REPORTS_DIR = EVAL_DIR / "reports"


def deduplicated_doc_ids(results: list[dict[str, Any]]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in results:
        doc_id = str(item.get("doc_id") or "")
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            ordered.append(doc_id)
    return ordered


def calibrate_threshold(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate candidate cosine-distance thresholds across answerable vs unanswerable queries."""
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    candidates = [round(0.45 + 0.05 * i, 2) for i in range(11)]  # 0.45 .. 0.95
    sweep: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for th in candidates:
        ans_pass = sum(1 for r in answerable if r["best_distance"] is not None and r["best_distance"] <= th)
        unans_refuse = sum(1 for r in unanswerable if r["best_distance"] is None or r["best_distance"] > th)
        ans_rate = (ans_pass / len(answerable)) if answerable else 0.0
        refusal_rate = (unans_refuse / len(unanswerable)) if unanswerable else 0.0
        balanced = (ans_rate + refusal_rate) / 2.0
        row = {
            "threshold": th,
            "answerable_pass_rate": round(ans_rate, 4),
            "refusal_accuracy": round(refusal_rate, 4),
            "balanced_accuracy": round(balanced, 4),
        }
        sweep.append(row)
        if best is None or row["balanced_accuracy"] > best["balanced_accuracy"]:
            best = row

    ans_dists = sorted(r["best_distance"] for r in answerable if r["best_distance"] is not None)
    unans_dists = sorted(r["best_distance"] for r in unanswerable if r["best_distance"] is not None)
    return {
        "recommended_threshold": best["threshold"] if best else 0.75,
        "best_balanced_accuracy": best["balanced_accuracy"] if best else 0.0,
        "answerable_distance_range": [ans_dists[0], ans_dists[-1]] if ans_dists else [],
        "unanswerable_distance_range": [unans_dists[0], unans_dists[-1]] if unans_dists else [],
        "sweep": sweep,
    }


def evaluate_config(config: EvalConfig, dataset: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        client = chromadb.PersistentClient(path=tmp_dir)
        collection = client.get_or_create_collection(
            name=f"eval_{config.mode}_{config.chunk_size}_{config.overlap}",
            metadata={"hnsw:space": "cosine"},
        )
        chunk_count = seed_demo_knowledge(
            collection,
            chunk_size=config.chunk_size,
            overlap=config.overlap,
        )

        r1_list: list[float] = []
        r3_list: list[float] = []
        r5_list: list[float] = []
        mrr_list: list[float] = []
        ndcg_list: list[float] = []
        refusal_hits: list[float] = []
        per_query: list[dict[str, Any]] = []
        reranker_active_any = False

        for row in dataset:
            out = retrieve_with_relevance(
                row["question"],
                n_results=config.top_k,
                mode=config.mode,
                relevance_threshold=threshold,
                use_reranker=config.use_reranker,
                collection=collection,
            )
            reranker_active_any = reranker_active_any or bool(out["reranked"])
            candidate_doc_ids = deduplicated_doc_ids(out["candidates"])
            filtered_doc_ids = deduplicated_doc_ids(out["results"])

            if row["answerable"]:
                expected = row["expected_doc_ids"]
                r1 = recall_at_k(candidate_doc_ids, expected, 1)
                r3 = recall_at_k(candidate_doc_ids, expected, 3)
                r5 = recall_at_k(candidate_doc_ids, expected, 5)
                mrr = reciprocal_rank(candidate_doc_ids, expected)
                ndcg = ndcg_at_k(candidate_doc_ids, expected, 5)
                r1_list.append(r1)
                r3_list.append(r3)
                r5_list.append(r5)
                mrr_list.append(mrr)
                ndcg_list.append(ndcg)
                q_summary = {
                    "id": row["id"],
                    "category": row["category"],
                    "answerable": True,
                    "best_distance": out["best_distance"],
                    "sufficient_evidence": out["sufficient_evidence"],
                    "retrieved_doc_ids": candidate_doc_ids,
                    "recall_at_1": round(r1, 4),
                    "recall_at_3": round(r3, 4),
                    "recall_at_5": round(r5, 4),
                    "mrr": round(mrr, 4),
                    "ndcg_at_5": round(ndcg, 4),
                }
            else:
                refused = not out["sufficient_evidence"]
                refusal_hits.append(1.0 if refused else 0.0)
                q_summary = {
                    "id": row["id"],
                    "category": row["category"],
                    "answerable": False,
                    "best_distance": out["best_distance"],
                    "sufficient_evidence": out["sufficient_evidence"],
                    "refused_correctly": refused,
                    "filtered_doc_ids": filtered_doc_ids,
                }
            per_query.append(q_summary)

        elapsed_s = round(time.perf_counter() - start, 3)
        calibration = calibrate_threshold(per_query)

        return {
            "config": {
                "name": config.name,
                "mode": config.mode,
                "chunk_size": config.chunk_size,
                "overlap": config.overlap,
                "use_reranker_requested": config.use_reranker,
                "reranker_actually_used": reranker_active_any,
                "top_k": config.top_k,
                "threshold_used": threshold,
                "indexed_chunks": chunk_count,
            },
            "metrics": {
                "recall_at_1": summarize_mean(r1_list),
                "recall_at_3": summarize_mean(r3_list),
                "recall_at_5": summarize_mean(r5_list),
                "mrr": summarize_mean(mrr_list),
                "ndcg_at_5": summarize_mean(ndcg_list),
                "refusal_accuracy": summarize_mean(refusal_hits),
                "answerable_queries": len(r1_list),
                "unanswerable_queries": len(refusal_hits),
            },
            "calibration": calibration,
            "runtime_seconds": elapsed_s,
            "per_query": per_query,
        }


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# IP-SAKTI Sahayak — Retrieval Evaluation Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Embedding Model:** `{report['embedding_model']}`",
        f"- **Dataset:** `{report['dataset_count']}` curated queries ({report['answerable_count']} answerable, {report['unanswerable_count']} out-of-scope/insufficient-evidence)",
        f"- **Relevance Cosine-Distance Threshold Evaluated:** `{report['threshold_evaluated']}`",
        f"- **Platform / Python:** {report['runtime_env']['platform']} · Python {report['runtime_env']['python']}",
        "",
        "## Retrieval Baseline & Chunking Comparison",
        "",
        "| Configuration | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Refusal Acc | Reranker Used | Time (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for res in report["results"]:
        cfg = res["config"]
        m = res["metrics"]
        lines.append(
            f"| {cfg['name']} | {cfg['indexed_chunks']} | {m['recall_at_1']:.4f} | {m['recall_at_3']:.4f} | "
            f"{m['recall_at_5']:.4f} | {m['mrr']:.4f} | {m['ndcg_at_5']:.4f} | {m['refusal_accuracy']:.4f} | "
            f"{'Yes' if cfg['reranker_actually_used'] else 'No (fallback/off)'} | {res['runtime_seconds']} |"
        )

    hybrid_cal = next(
        (r["calibration"] for r in report["results"] if r["config"]["mode"] == "hybrid" and r["config"]["chunk_size"] == 1100),
        report["results"][0]["calibration"],
    )
    lines.extend([
        "",
        "## Cosine-Distance Threshold Calibration (Hybrid 1100/160)",
        "",
        f"- **Answerable best-distance range:** `{hybrid_cal['answerable_distance_range']}`",
        f"- **Unanswerable best-distance range:** `{hybrid_cal['unanswerable_distance_range']}`",
        f"- **Recommended calibrated threshold:** `{hybrid_cal['recommended_threshold']}` (balanced accuracy `{hybrid_cal['best_balanced_accuracy']:.4f}`)",
        "",
        "| Cosine Distance Threshold | Answerable Pass Rate | Unanswerable Refusal Acc | Balanced Accuracy |",
        "|---:|---:|---:|---:|",
    ])
    for row in hybrid_cal["sweep"]:
        lines.append(
            f"| {row['threshold']:.2f} | {row['answerable_pass_rate']:.4f} | {row['refusal_accuracy']:.4f} | {row['balanced_accuracy']:.4f} |"
        )

    lines.extend([
        "",
        "## Notes & Corpus Scope",
        "",
        "- ChromaDB cosine distance (`1 - cosine_similarity`) is a distance metric where lower means closer; it is not a calibrated probability or confidence percentage.",
        "- All queries are evaluated against the 6 bundled practice-example passages (`DEMO_KNOWLEDGE`). Because each practice passage is ~250–350 characters, `1100/160` produces 6 single-chunk documents while `220/40` splits them into 12 chunks.",
        "- Optional Cross-Encoder reranking only activates when `cross-encoder/ms-marco-MiniLM-L-6-v2` is cached/reachable; otherwise the pipeline safely falls back without reranking.",
    ])
    return "\n".join(lines) + "\n"


def run_retrieval_evaluation(threshold: float = 0.72) -> dict[str, Any]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    results = [evaluate_config(cfg, dataset, threshold) for cfg in BASELINE_CONFIGS]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": EMBEDDING_MODEL,
        "dataset_count": len(dataset),
        "answerable_count": sum(1 for r in dataset if r["answerable"]),
        "unanswerable_count": sum(1 for r in dataset if not r["answerable"]),
        "threshold_evaluated": threshold,
        "runtime_env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "results": results,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "retrieval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS_DIR / "retrieval_report.md").write_text(render_markdown_report(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate IP-SAKTI Sahayak retrieval baselines.")
    parser.add_argument("--threshold", type=float, default=0.72, help="Chroma cosine-distance threshold to evaluate.")
    args = parser.parse_args()
    out = run_retrieval_evaluation(threshold=args.threshold)
    print(f"Evaluated {len(out['results'])} configurations across {out['dataset_count']} queries.")
    for item in out["results"]:
        print(item["config"]["name"], "->", item["metrics"])
