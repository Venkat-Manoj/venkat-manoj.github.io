"""End-to-end answer evaluation: strict citation integrity, refusal breakdown, and lexical grounding."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import chromadb
from dotenv import load_dotenv

from app.agent import run_ip_sakti_agent
from app.knowledge import retrieve_with_relevance, seed_demo_knowledge
from evaluation.evaluate_retrieval import _build_official_cached_collection
from evaluation.metrics import citation_precision_recall, lexical_grounding_overlap, summarize_mean

EVAL_DIR = Path(__file__).resolve().parent
LEGACY_DATASET_PATH = EVAL_DIR / "dataset.json"
OFFICIAL_DATASET_PATH = EVAL_DIR / "dataset_official.json"
REPORTS_DIR = EVAL_DIR / "reports"


def evaluate_answers(
    *,
    corpus: str = "official",
    use_live_groq: bool = False,
    threshold: float | None = None,
    mode: str = "hybrid",
    use_reranker: bool = False,
    n_results: int = 4,
    limit: int | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    resolved_threshold = (0.46 if corpus == "official" else 0.72) if threshold is None else float(threshold)
    original_key = os.environ.get("GROQ_API_KEY")
    if use_live_groq:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        load_dotenv(BACKEND_DIR / ".env", override=True)
    else:
        os.environ["GROQ_API_KEY"] = ""

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = "official_answer_report" if corpus == "official" else "answer_report"
    ckpt_path = REPORTS_DIR / f"{stem}.checkpoint.json"

    try:
        if corpus == "official":
            payload = json.loads(OFFICIAL_DATASET_PATH.read_text(encoding="utf-8"))
            dataset = [item for item in payload["items"] if item.get("split") == "test"]
            if limit is not None:
                dataset = dataset[:limit]
            collection, _, _ = _build_official_cached_collection(1100, 160)
            tmp_ctx = None
        else:
            dataset = json.loads(LEGACY_DATASET_PATH.read_text(encoding="utf-8"))
            if limit is not None:
                dataset = dataset[:limit]
            tmp_ctx = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
            client = chromadb.PersistentClient(path=tmp_ctx.name)
            collection = client.get_or_create_collection(name="eval_answers", metadata={"hnsw:space": "cosine"})
            seed_demo_knowledge(collection)

        def search_fn(query: str, n_results: int = n_results) -> list[dict[str, Any]]:
            return retrieve_with_relevance(
                query,
                n_results=n_results,
                mode=mode,
                relevance_threshold=resolved_threshold,
                use_reranker=use_reranker,
                collection=collection,
            )["results"]

        # Warm models once before starting API pacing.
        _ = search_fn("patents traditional knowledge warmup", n_results=n_results)

        completed_by_id: dict[str, dict[str, Any]] = {}
        if resume and ckpt_path.exists():
            try:
                saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
                for rec in saved.get("details") or []:
                    completed_by_id[rec["id"]] = rec
                print(f"[ans-eval] Resuming from checkpoint ({len(completed_by_id)} completed).", flush=True)
            except Exception:
                completed_by_id = {}

        details: list[dict[str, Any]] = []
        for idx, row in enumerate(dataset, start=1):
            if row["id"] in completed_by_id:
                details.append(completed_by_id[row["id"]])
                continue

            print(f"[ans-eval] ({idx}/{len(dataset)}) {row['id']}...", flush=True)
            response = run_ip_sakti_agent(
                row["question"],
                search_fn,
                rate_limit_retries=5 if use_live_groq else 0,
            )
            print(
                f"[ans-eval]   -> mode={response.get('mode')} reason={response.get('fallback_reason')}",
                flush=True,
            )

            citations = response.get("citations") or []
            verif = response.get("citation_verification") or {}
            cited_eids = set(verif.get("cited_ids") or [])
            if response.get("mode") == "groq-rag-tool-calling" and cited_eids:
                cited_items = [c for c in citations if c.get("evidence_id") in cited_eids]
            else:
                cited_items = citations
            cited_doc_ids = [str(c.get("doc_id")) for c in cited_items if c.get("doc_id")]

            rec = {
                "id": row["id"],
                "split": row.get("split"),
                "category": row["category"],
                "answerable": row["answerable"],
                "unanswerable_type": row.get("unanswerable_type"),
                "expected_doc_ids": row.get("expected_doc_ids", []),
                "question": row["question"],
                "mode": response.get("mode"),
                "fallback_reason": response.get("fallback_reason"),
                "answer": response.get("answer"),
                "claims": response.get("claims") or [],
                "cited_doc_ids": cited_doc_ids,
                "cited_sources_pages": [
                    {
                        "evidence_id": c.get("evidence_id"),
                        "doc_id": c.get("doc_id"),
                        "source": c.get("source"),
                        "page": c.get("page"),
                        "distance": c.get("distance"),
                        "text": c.get("text"),
                    }
                    for c in cited_items
                ],
                "citation_verification": verif,
            }
            details.append(rec)
            completed_by_id[row["id"]] = rec
            if use_live_groq:
                ckpt_path.write_text(json.dumps({"details": details}, indent=2), encoding="utf-8")
                if idx < len(dataset):
                    time.sleep(15.0 if citations else 3.5)

        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    finally:
        if original_key is None:
            os.environ.pop("GROQ_API_KEY", None)
        else:
            os.environ["GROQ_API_KEY"] = original_key

    precisions: list[float] = []
    recalls: list[float] = []
    grounding_overlaps: list[float] = []
    refusals: list[float] = []
    oos_refusals: list[float] = []
    ie_refusals: list[float] = []
    integrity_passes: list[float] = []
    live_groq_successes = 0
    fallback_count = 0

    row_by_id = {r["id"]: r for r in dataset}
    for rec in details:
        row = row_by_id[rec["id"]]
        verif = rec.get("citation_verification") or {}
        integrity = verif.get("citation_integrity") or {}
        if rec.get("mode") == "groq-rag-tool-calling":
            live_groq_successes += 1
        elif "fallback" in str(rec.get("mode") or ""):
            fallback_count += 1
        integrity_passes.append(1.0 if bool(integrity.get("valid", verif.get("valid"))) else 0.0)

        if row["answerable"]:
            if rec.get("mode") != "insufficient-evidence":
                p, r = citation_precision_recall(rec["cited_doc_ids"], row["expected_doc_ids"])
            else:
                p, r = 0.0, 0.0
            precisions.append(p)
            recalls.append(r)
            overlap = lexical_grounding_overlap(
                rec.get("answer", ""),
                [str(c.get("text", "")) for c in rec.get("cited_sources_pages") or []],
            )
            grounding_overlaps.append(overlap)
        else:
            refused = rec.get("mode") == "insufficient-evidence"
            refusals.append(1.0 if refused else 0.0)
            utype = row.get("unanswerable_type") or row.get("category")
            if utype == "out_of_scope":
                oos_refusals.append(1.0 if refused else 0.0)
            elif utype == "insufficient_evidence":
                ie_refusals.append(1.0 if refused else 0.0)

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": corpus,
        "live_groq_used": use_live_groq,
        "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b") if use_live_groq else None,
        "retrieval_mode": mode,
        "use_reranker": use_reranker,
        "threshold": resolved_threshold,
        "dataset_count": len(dataset),
        "metrics": {
            "citation_precision": summarize_mean(precisions),
            "citation_recall": summarize_mean(recalls),
            "citation_integrity_pass_rate": summarize_mean(integrity_passes),
            "refusal_accuracy": summarize_mean(refusals),
            "out_of_scope_refusal_rate": summarize_mean(oos_refusals) if oos_refusals else None,
            "insufficient_evidence_refusal_rate": summarize_mean(ie_refusals) if ie_refusals else None,
            "lexical_grounding_overlap": summarize_mean(grounding_overlaps),
            "groq_rag_answered_count": live_groq_successes,
            "retrieval_fallback_count": fallback_count,
        },
        "details": details,
    }
    (REPORTS_DIR / f"{stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if ckpt_path.exists() and limit is None:
        ckpt_path.unlink(missing_ok=True)

    m = summary["metrics"]
    md_lines = [
        f"# IP-SAKTI Sahayak — {'Official Test' if corpus == 'official' else 'Legacy'} End-to-End Answer & Citation Report",
        "",
        f"- **Generated (UTC):** {summary['generated_at']}",
        f"- **Execution Mode:** {'Live Groq (`' + str(summary['model']) + '`) + RAG Tool-Calling' if use_live_groq else 'Deterministic Retrieval-Only Offline Baseline (CI-safe)'}",
        f"- **Corpus / Queries:** `{corpus}` (`{summary['dataset_count']}` held-out test queries)",
        f"- **Retrieval Mode / Reranker / Threshold:** `{mode}` / `{use_reranker}` / `{resolved_threshold}`",
        "",
        "## Citation Integrity, Refusal & Grounding Proxy Metrics",
        "",
        "| Metric | Measured Score | Evaluation Method & Scope |",
        "|---|---:|---|",
        f"| Citation Integrity Pass Rate | {m['citation_integrity_pass_rate']:.4f} | Programmatic strict claim-by-claim ID ↔ (source, page) pairing |",
        f"| Citation Precision (Doc-level) | {m['citation_precision']:.4f} | Deterministic (cited doc IDs vs gold doc IDs) |",
        f"| Citation Recall (Doc-level) | {m['citation_recall']:.4f} | Deterministic (gold doc IDs covered by citations) |",
        f"| Overall Unanswerable Refusal Rate | {m['refusal_accuracy']:.4f} | End-to-end (`mode == 'insufficient-evidence'`) |",
    ]
    if m["out_of_scope_refusal_rate"] is not None:
        md_lines.append(
            f"| Out-of-Scope Refusal Rate | {m['out_of_scope_refusal_rate']:.4f} | End-to-end out-of-scope test queries |"
        )
    if m["insufficient_evidence_refusal_rate"] is not None:
        md_lines.append(
            f"| Insufficient-Evidence Refusal Rate | {m['insufficient_evidence_refusal_rate']:.4f} | Domain-adjacent insufficient-evidence test queries (retriever gate + grounded abstention) |"
        )
    md_lines.extend([
        f"| Lexical Grounding Overlap | {m['lexical_grounding_overlap']:.4f} | **Surface token-overlap proxy only** — NOT a factual faithfulness metric; see `claim_audit_report.md` for manual claim verification |",
        "",
        f"- **Live Groq RAG answered:** `{m['groq_rag_answered_count']}` · **Retrieval-only fallbacks:** `{m['retrieval_fallback_count']}`",
    ])
    (REPORTS_DIR / f"{stem}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate IP-SAKTI Sahayak end-to-end answers and citations.")
    parser.add_argument("--corpus", choices=["official", "legacy"], default="official")
    parser.add_argument("--live-groq", action="store_true", help="Use configured GROQ_API_KEY instead of offline fallback mode.")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--use-reranker", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    res = evaluate_answers(
        corpus=args.corpus,
        use_live_groq=args.live_groq,
        threshold=args.threshold,
        mode=args.mode,
        use_reranker=args.use_reranker,
        limit=args.limit,
        resume=args.resume,
    )
    print(json.dumps(res["metrics"], indent=2))
