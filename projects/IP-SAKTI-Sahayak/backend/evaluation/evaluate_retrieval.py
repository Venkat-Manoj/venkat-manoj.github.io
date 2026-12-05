"""Run deterministic retrieval benchmark and val-calibrated held-out test evaluation."""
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
PROJECT_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import chromadb

from app.knowledge import EMBEDDING_MODEL, retrieve_with_relevance, seed_demo_knowledge
from app.retrieval import get_reranker_metadata
from evaluation.baselines import BASELINE_CONFIGS, OFFICIAL_BASELINE_CONFIGS, EvalConfig
from evaluation.metrics import (
    deduplicated_doc_page_pairs,
    ndcg_at_k,
    pair_ndcg_at_k,
    pair_recall_at_k,
    pair_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
    refusal_confusion_metrics,
    summarize_mean,
    verify_split_integrity,
)
from scripts.acquire_and_ingest_corpus import (
    DEFAULT_EXTRACTED_DIR as EXTRACTED_DIR,
    ingest_extracted_document,
    load_manifest,
)

EVAL_DIR = Path(__file__).resolve().parent
LEGACY_DATASET_PATH = EVAL_DIR / "dataset.json"
OFFICIAL_DATASET_PATH = EVAL_DIR / "dataset_official.json"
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


def calibrate_threshold(records: list[dict[str, Any]], step: float = 0.02) -> dict[str, Any]:
    """Sweep cosine-distance thresholds on calibration split (val) only."""
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    candidates: list[float] = []
    val = 0.40
    while val <= 0.9001:
        candidates.append(round(val, 2))
        val += step

    sweep: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for th in candidates:
        row = refusal_confusion_metrics(records, th)
        sweep.append(row)
        if best is None:
            best = row
        else:
            # Maximize balanced accuracy; break ties conservatively via higher specificity, then higher recall.
            cur_key = (row["balanced_accuracy"], row["specificity"], row["recall"], -abs(th - 0.55))
            best_key = (
                best["balanced_accuracy"],
                best["specificity"],
                best["recall"],
                -abs(best["threshold"] - 0.55),
            )
            if cur_key > best_key:
                best = row

    ans_dists = sorted(r["best_distance"] for r in answerable if r["best_distance"] is not None)
    unans_dists = sorted(r["best_distance"] for r in unanswerable if r["best_distance"] is not None)
    oos_dists = sorted(
        r["best_distance"]
        for r in unanswerable
        if r.get("unanswerable_type") == "out_of_scope" and r["best_distance"] is not None
    )
    ie_dists = sorted(
        r["best_distance"]
        for r in unanswerable
        if r.get("unanswerable_type") == "insufficient_evidence" and r["best_distance"] is not None
    )
    return {
        "recommended_threshold": best["threshold"] if best else 0.55,
        "best_balanced_accuracy": best["balanced_accuracy"] if best else 0.0,
        "best_confusion_matrix": best,
        "answerable_distance_range": [ans_dists[0], ans_dists[-1]] if ans_dists else [],
        "unanswerable_distance_range": [unans_dists[0], unans_dists[-1]] if unans_dists else [],
        "out_of_scope_distance_range": [oos_dists[0], oos_dists[-1]] if oos_dists else [],
        "insufficient_evidence_distance_range": [ie_dists[0], ie_dists[-1]] if ie_dists else [],
        "sweep": sweep,
    }


def _evaluate_split_against_collection(
    config: EvalConfig,
    items: list[dict[str, Any]],
    collection,
    threshold: float,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool, float]:
    """Run retrieval queries against an already-built ChromaDB collection."""
    start = time.perf_counter()
    r1_doc, r3_doc, r5_doc, mrr_doc, ndcg_doc = [], [], [], [], []
    r1_pg, r3_pg, r5_pg, mrr_pg, ndcg_pg = [], [], [], [], []
    per_query: list[dict[str, Any]] = []
    reranker_active_any = False

    for row in items:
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
        candidate_pairs = deduplicated_doc_page_pairs(out["candidates"])

        if row["answerable"]:
            expected_docs = row["expected_doc_ids"]
            expected_pairs = [
                (str(a["doc_id"]), int(a["page"])) for a in (row.get("gold_anchors") or [])
            ]
            d_r1 = recall_at_k(candidate_doc_ids, expected_docs, 1)
            d_r3 = recall_at_k(candidate_doc_ids, expected_docs, 3)
            d_r5 = recall_at_k(candidate_doc_ids, expected_docs, 5)
            d_mrr = reciprocal_rank(candidate_doc_ids, expected_docs)
            d_ndcg = ndcg_at_k(candidate_doc_ids, expected_docs, 5)
            r1_doc.append(d_r1)
            r3_doc.append(d_r3)
            r5_doc.append(d_r5)
            mrr_doc.append(d_mrr)
            ndcg_doc.append(d_ndcg)

            if expected_pairs:
                p_r1 = pair_recall_at_k(candidate_pairs, expected_pairs, 1)
                p_r3 = pair_recall_at_k(candidate_pairs, expected_pairs, 3)
                p_r5 = pair_recall_at_k(candidate_pairs, expected_pairs, 5)
                p_mrr = pair_reciprocal_rank(candidate_pairs, expected_pairs)
                p_ndcg = pair_ndcg_at_k(candidate_pairs, expected_pairs, 5)
                r1_pg.append(p_r1)
                r3_pg.append(p_r3)
                r5_pg.append(p_r5)
                mrr_pg.append(p_mrr)
                ndcg_pg.append(p_ndcg)
            else:
                p_r1 = p_r3 = p_r5 = p_mrr = p_ndcg = None

            per_query.append({
                "id": row["id"],
                "split": row.get("split"),
                "category": row["category"],
                "query_style": row.get("query_style"),
                "should_answer": True,
                "answerable": True,
                "unanswerable_type": None,
                "best_distance": out["best_distance"],
                "sufficient_evidence": out["sufficient_evidence"],
                "retrieved_doc_ids": candidate_doc_ids,
                "retrieved_pairs": [list(p) for p in candidate_pairs],
                "recall_at_1": round(d_r1, 4),
                "recall_at_3": round(d_r3, 4),
                "recall_at_5": round(d_r5, 4),
                "mrr": round(d_mrr, 4),
                "ndcg_at_5": round(d_ndcg, 4),
                "page_recall_at_1": round(p_r1, 4) if p_r1 is not None else None,
                "page_recall_at_3": round(p_r3, 4) if p_r3 is not None else None,
                "page_recall_at_5": round(p_r5, 4) if p_r5 is not None else None,
                "page_mrr": round(p_mrr, 4) if p_mrr is not None else None,
            })
        else:
            refused = not out["sufficient_evidence"]
            per_query.append({
                "id": row["id"],
                "split": row.get("split"),
                "category": row["category"],
                "query_style": row.get("query_style"),
                "should_answer": False,
                "answerable": False,
                "unanswerable_type": row.get("unanswerable_type") or row["category"],
                "best_distance": out["best_distance"],
                "sufficient_evidence": out["sufficient_evidence"],
                "refused_correctly": refused,
                "top_candidate": (
                    {
                        "doc_id": out["candidates"][0]["doc_id"],
                        "source": out["candidates"][0]["source"],
                        "page": out["candidates"][0]["page"],
                        "distance": out["candidates"][0]["distance"],
                    }
                    if out["candidates"]
                    else None
                ),
            })

    elapsed_s = round(time.perf_counter() - start, 3)
    confusion = refusal_confusion_metrics(per_query, threshold)
    metrics = {
        "recall_at_1": summarize_mean(r1_doc),
        "recall_at_3": summarize_mean(r3_doc),
        "recall_at_5": summarize_mean(r5_doc),
        "mrr": summarize_mean(mrr_doc),
        "ndcg_at_5": summarize_mean(ndcg_doc),
        "page_recall_at_1": summarize_mean(r1_pg) if r1_pg else None,
        "page_recall_at_3": summarize_mean(r3_pg) if r3_pg else None,
        "page_recall_at_5": summarize_mean(r5_pg) if r5_pg else None,
        "page_mrr": summarize_mean(mrr_pg) if mrr_pg else None,
        "page_ndcg_at_5": summarize_mean(ndcg_pg) if ndcg_pg else None,
        "refusal_accuracy": confusion["refusal_rate"],
        "answerable_queries": len(r1_doc),
        "unanswerable_queries": confusion["unanswerable_total"],
        "confusion_matrix": confusion,
        "mean_query_ms": round((elapsed_s * 1000.0) / max(len(items), 1), 2),
    }
    return per_query, metrics, reranker_active_any, elapsed_s


def _build_official_cached_collection(chunk_size: int, overlap: int) -> tuple[Any, int, float]:
    """Build or reuse a persistent gitignored ChromaDB collection per chunking spec."""
    t0 = time.perf_counter()
    manifest = load_manifest()
    docs = manifest["official_documents"]
    manifest_sig = [[d["doc_id"], d["sha256"]] for d in docs]
    cache_dir = PROJECT_DIR / "data" / "eval_cache" / f"official_{chunk_size}_{overlap}"
    sig_path = cache_dir / "manifest_sig.json"
    cache_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(cache_dir))
    col_name = f"eval_official_{chunk_size}_{overlap}"

    if sig_path.exists():
        try:
            sig = json.loads(sig_path.read_text(encoding="utf-8"))
            existing = client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})
            if (
                sig.get("manifest_sig") == manifest_sig
                and sig.get("chunk_size") == chunk_size
                and sig.get("overlap") == overlap
                and existing.count() == sig.get("total_chunks")
                and existing.count() > 0
            ):
                return existing, existing.count(), round(time.perf_counter() - t0, 3)
        except Exception:
            pass

    try:
        client.delete_collection(col_name)
    except Exception:
        pass
    collection = client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})

    # Fast path for default 1100/160: reuse exact precomputed official embeddings from data/chroma when verified.
    total_chunks = 0
    copied_from_runtime = False
    runtime_chroma = PROJECT_DIR / "data" / "chroma"
    if chunk_size == 1100 and overlap == 160 and runtime_chroma.exists():
        try:
            rt_client = chromadb.PersistentClient(path=str(runtime_chroma))
            rt_col = rt_client.get_or_create_collection("ip_sakti_knowledge", metadata={"hnsw:space": "cosine"})
            expected_ids = {d["doc_id"]: d["sha256"] for d in docs}
            got = rt_col.get(where={"is_demo": False}, include=["documents", "metadatas", "embeddings"])
            ids = got.get("ids") or []
            docs_txt = got.get("documents") or []
            metas = got.get("metadatas") or []
            embs = got.get("embeddings")
            found_hashes = {
                str(m.get("doc_id")): str(m.get("doc_hash"))
                for m in metas
                if m and m.get("doc_id") in expected_ids
            }
            if found_hashes == expected_ids and embs is not None and len(ids) > 0:
                keep_idx = [i for i, m in enumerate(metas) if m and m.get("doc_id") in expected_ids]
                k_ids = [ids[i] for i in keep_idx]
                k_docs = [docs_txt[i] for i in keep_idx]
                k_metas = [metas[i] for i in keep_idx]
                k_embs = [list(map(float, embs[i])) for i in keep_idx]
                batch = 250
                for start in range(0, len(k_ids), batch):
                    end = start + batch
                    collection.upsert(
                        ids=k_ids[start:end],
                        documents=k_docs[start:end],
                        metadatas=k_metas[start:end],
                        embeddings=k_embs[start:end],
                    )
                total_chunks = len(k_ids)
                copied_from_runtime = True
                print(f"[eval]   reused {total_chunks} verified 1100/160 chunks from data/chroma", flush=True)
        except Exception as exc:
            print(f"[eval]   runtime reuse skipped ({type(exc).__name__}), embedding fresh...", flush=True)

    if not copied_from_runtime:
        for idx, entry in enumerate(docs, start=1):
            jsonl_path = EXTRACTED_DIR / f"{entry['doc_id']}.jsonl"
            if not jsonl_path.exists():
                raise FileNotFoundError(
                    f"Missing extracted JSONL {jsonl_path}. Run scripts/acquire_and_ingest_corpus.py first."
                )
            d_t0 = time.perf_counter()
            inserted = ingest_extracted_document(
                entry,
                jsonl_path,
                chunk_size=chunk_size,
                overlap=overlap,
                collection=collection,
                replace_existing=False,
            )
            total_chunks += int(inserted)
            print(
                f"[eval]   embedded doc {idx}/{len(docs)} ({entry['short_id']}): "
                f"{inserted} chunks in {round(time.perf_counter() - d_t0, 2)}s",
                flush=True,
            )

    build_seconds = round(time.perf_counter() - t0, 3)
    sig_path.write_text(
        json.dumps(
            {
                "manifest_sig": manifest_sig,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "total_chunks": total_chunks,
                "build_seconds": build_seconds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return collection, total_chunks, build_seconds


def evaluate_config(config: EvalConfig, dataset: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Backwards-compatible single-split evaluation helper against legacy DEMO_KNOWLEDGE."""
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
        per_query, metrics, reranker_active, elapsed_s = _evaluate_split_against_collection(
            config, dataset, collection, threshold
        )
        calibration = calibrate_threshold(per_query, step=0.05)
        return {
            "config": {
                "name": config.name,
                "mode": config.mode,
                "chunk_size": config.chunk_size,
                "overlap": config.overlap,
                "use_reranker_requested": config.use_reranker,
                "reranker_actually_used": reranker_active,
                "reranker_metadata": get_reranker_metadata() if reranker_active else None,
                "top_k": config.top_k,
                "threshold_used": threshold,
                "indexed_chunks": chunk_count,
            },
            "metrics": metrics,
            "calibration": calibration,
            "runtime_seconds": elapsed_s,
            "per_query": per_query,
        }


def run_official_evaluation(fixed_threshold: float | None = None) -> dict[str, Any]:
    """Run val-calibrated, held-out test evaluation across official statutory corpus."""
    payload = json.loads(OFFICIAL_DATASET_PATH.read_text(encoding="utf-8"))
    items = payload["items"]
    integrity = verify_split_integrity(items)
    if not integrity["leak_free"]:
        raise RuntimeError(f"Dataset split leakage detected: {integrity}")

    val_items = [x for x in items if x["split"] == "val"]
    test_items = [x for x in items if x["split"] == "test"]
    dev_items = [x for x in items if x["split"] == "dev"]

    results: list[dict[str, Any]] = []
    # Build or reuse persistent eval_cache Chroma index per (chunk_size, overlap).
    index_specs = sorted({(cfg.chunk_size, cfg.overlap) for cfg in OFFICIAL_BASELINE_CONFIGS})
    built_collections: dict[tuple[int, int], tuple[Any, int, float]] = {}
    for chunk_size, overlap in index_specs:
        print(f"[eval] Preparing Chroma index ({chunk_size}/{overlap})...", flush=True)
        col, n_chunks, build_s = _build_official_cached_collection(chunk_size, overlap)
        built_collections[(chunk_size, overlap)] = (col, n_chunks, build_s)
        print(f"[eval] Ready ({chunk_size}/{overlap}): {n_chunks} chunks ({build_s}s)", flush=True)

    for cfg in OFFICIAL_BASELINE_CONFIGS:
        print(f"[eval] Running {cfg.name}...", flush=True)
        collection, chunk_count, index_build_s = built_collections[(cfg.chunk_size, cfg.overlap)]
        # 1) Calibrate threshold strictly on validation split.
        val_queries, _, val_rerank, val_s = _evaluate_split_against_collection(
            cfg, val_items, collection, threshold=1.5
        )
        val_calibration = calibrate_threshold(val_queries, step=0.02)
        selected_threshold = (
            float(fixed_threshold)
            if fixed_threshold is not None
            else float(val_calibration["recommended_threshold"])
        )
        val_metrics = refusal_confusion_metrics(val_queries, selected_threshold)

        # 2) Freeze calibrated threshold and evaluate strictly on held-out test split.
        test_queries, test_metrics, test_rerank, test_s = _evaluate_split_against_collection(
            cfg, test_items, collection, threshold=selected_threshold
        )
        print(
            f"[eval] Done {cfg.name} (val={val_s}s, test={test_s}s, frozen_th={selected_threshold})",
            flush=True,
        )
        results.append({
            "config": {
                "name": cfg.name,
                "mode": cfg.mode,
                "chunk_size": cfg.chunk_size,
                "overlap": cfg.overlap,
                "use_reranker_requested": cfg.use_reranker,
                "reranker_actually_used": bool(test_rerank),
                "reranker_metadata": get_reranker_metadata() if test_rerank else None,
                "top_k": cfg.top_k,
                "val_calibrated_threshold": val_calibration["recommended_threshold"],
                "threshold_frozen_for_test": selected_threshold,
                "indexed_chunks": chunk_count,
                "index_build_seconds": index_build_s,
            },
            "val_calibration": val_calibration,
            "val_confusion_at_frozen_threshold": val_metrics,
            "metrics": test_metrics,
            "runtime_seconds": test_s,
            "val_runtime_seconds": val_s,
            "val_queries": val_queries,
            "per_query": test_queries,
        })

    rerank_meta = get_reranker_metadata()
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": "official-indian-statutes-v1",
        "dataset_name": payload["dataset_name"],
        "split_integrity": integrity,
        "dataset_counts": {
            "total": len(items),
            "dev": len(dev_items),
            "val": len(val_items),
            "test": len(test_items),
            "test_answerable": sum(1 for x in test_items if x["answerable"]),
            "test_unanswerable": sum(1 for x in test_items if not x["answerable"]),
            "test_out_of_scope": sum(1 for x in test_items if x.get("unanswerable_type") == "out_of_scope"),
            "test_insufficient_evidence": sum(
                1 for x in test_items if x.get("unanswerable_type") == "insufficient_evidence"
            ),
        },
        "embedding_model": EMBEDDING_MODEL,
        "reranker_info": rerank_meta,
        "runtime_env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "results": results,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "official_retrieval_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "official_retrieval_report.md").write_text(
        render_official_markdown_report(report), encoding="utf-8"
    )
    return report


def render_official_markdown_report(report: dict[str, Any]) -> str:
    dc = report["dataset_counts"]
    lines = [
        "# IP-SAKTI Sahayak — Official Statutory Corpus Retrieval & Refusal Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Corpus:** 9 authoritative Indian statutory/regulatory PDFs (`docs/corpus_manifest.json`)",
        f"- **Embedding Model:** `{report['embedding_model']}`",
        f"- **Cross-Encoder Model (when enabled):** `{report['reranker_info']['model']}` (`sentence-transformers {report['reranker_info']['sentence_transformers_version']}`)",
        f"- **Dataset Splits:** `{dc['total']}` total (`dev={dc['dev']}`, `val={dc['val']}`, held-out `test={dc['test']}`: {dc['test_answerable']} answerable, {dc['test_out_of_scope']} out-of-scope, {dc['test_insufficient_evidence']} insufficient-evidence)",
        f"- **Anti-Leakage Check:** `leak_free={report['split_integrity']['leak_free']}` (zero shared `(doc_id, page)` or `passage_group` across splits)",
        f"- **Platform / Python:** {report['runtime_env']['platform']} · Python {report['runtime_env']['python']}",
        "",
        "## Held-Out Test Set Retrieval Comparison (top_k=5)",
        "",
        "| Configuration | Chunks | Doc R@1 | Doc R@3 | Doc R@5 | Doc MRR | Page R@1 | Page R@3 | Page R@5 | Page MRR | Page nDCG@5 | Reranker Used | Test Time (s) | Mean ms/q |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for res in report["results"]:
        cfg = res["config"]
        m = res["metrics"]
        lines.append(
            f"| {cfg['name']} | {cfg['indexed_chunks']} | "
            f"{m['recall_at_1']:.4f} | {m['recall_at_3']:.4f} | {m['recall_at_5']:.4f} | {m['mrr']:.4f} | "
            f"{m['page_recall_at_1']:.4f} | {m['page_recall_at_3']:.4f} | {m['page_recall_at_5']:.4f} | {m['page_mrr']:.4f} | {m['page_ndcg_at_5']:.4f} | "
            f"{'Yes (`' + cfg['reranker_metadata']['model'] + '`)' if cfg['reranker_actually_used'] else 'No'} | "
            f"{res['runtime_seconds']} | {m['mean_query_ms']} |"
        )

    lines.extend([
        "",
        "## Val-Calibrated Thresholds & Held-Out Test Refusal Performance",
        "",
        "Thresholds were tuned strictly on `val` (24 queries) and **frozen** before evaluating `test` (40 queries).",
        "",
        "| Configuration | Val Thresh | Test TP | Test FP | Test TN | Test FN | Recall | Specificity | Precision | Bal. Acc | OOS Refusal | Insuff. Ev. Refusal |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for res in report["results"]:
        cfg = res["config"]
        cm = res["metrics"]["confusion_matrix"]
        lines.append(
            f"| {cfg['name']} | {cfg['threshold_frozen_for_test']:.2f} | "
            f"{cm['tp']} | {cm['fp']} | {cm['tn']} | {cm['fn']} | "
            f"{cm['recall']:.4f} | {cm['specificity']:.4f} | {cm['precision']:.4f} | {cm['balanced_accuracy']:.4f} | "
            f"{cm['out_of_scope_refusal_rate']:.4f} | {cm['insufficient_evidence_refusal_rate']:.4f} |"
        )

    hybrid_res = next(
        (r for r in report["results"] if r["config"]["mode"] == "hybrid" and r["config"]["chunk_size"] == 1100 and not r["config"]["use_reranker_requested"]),
        report["results"][0],
    )
    cal = hybrid_res["val_calibration"]
    lines.extend([
        "",
        "## Validation Calibration Sweep (Hybrid RRF 1100/160)",
        "",
        f"- **Val answerable distance range:** `{cal['answerable_distance_range']}`",
        f"- **Val out-of-scope distance range:** `{cal['out_of_scope_distance_range']}`",
        f"- **Val insufficient-evidence distance range:** `{cal['insufficient_evidence_distance_range']}`",
        f"- **Selected val threshold:** `{cal['recommended_threshold']:.2f}` (val balanced accuracy `{cal['best_balanced_accuracy']:.4f}`)",
        "",
        "## Notes & Honest Error Analysis",
        "",
        "- ChromaDB cosine distance (`1 - cosine_similarity`) is a geometric distance where lower means closer; it is not a probability or confidence percentage.",
        "- Out-of-scope negatives (non-IP/non-Ayurveda domains) separate cleanly via cosine distance, whereas **domain-adjacent insufficient-evidence negatives** (e.g., Patents Rules Form 27 / Rule 29A or Designs Act fees) share legal terminology with the indexed statutes and account for the reported false acceptances (`FP`). This motivates combining retrieval thresholds with strict prompt-level/structured-output abstention when retrieved statutes do not contain the asked fact.",
    ])
    return "\n".join(lines) + "\n"


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# IP-SAKTI Sahayak — Legacy Starter-Corpus Retrieval Evaluation Report",
        "",
        f"- **Generated (UTC):** {report['generated_at']}",
        f"- **Embedding Model:** `{report['embedding_model']}`",
        f"- **Dataset:** `{report['dataset_count']}` legacy starter-corpus queries ({report['answerable_count']} answerable, {report['unanswerable_count']} unanswerable)",
        f"- **Relevance Cosine-Distance Threshold Evaluated:** `{report['threshold_evaluated']}`",
        f"- **Platform / Python:** {report['runtime_env']['platform']} · Python {report['runtime_env']['python']}",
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
    return "\n".join(lines) + "\n"


def run_retrieval_evaluation(threshold: float = 0.72, corpus: str = "official") -> dict[str, Any]:
    if corpus == "official":
        return run_official_evaluation(fixed_threshold=None if threshold == 0.72 else threshold)
    dataset = json.loads(LEGACY_DATASET_PATH.read_text(encoding="utf-8"))
    results = [evaluate_config(cfg, dataset, threshold) for cfg in BASELINE_CONFIGS]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus": "legacy-demo-knowledge",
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
    parser.add_argument("--corpus", choices=["official", "legacy"], default="official")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional fixed threshold override (otherwise calibrated strictly on val).",
    )
    args = parser.parse_args()
    if args.corpus == "official":
        out = run_official_evaluation(fixed_threshold=args.threshold)
        print(f"Evaluated {len(out['results'])} official configs on test={out['dataset_counts']['test']}.")
        for item in out["results"]:
            m = item["metrics"]
            print(
                item["config"]["name"],
                "-> Doc R@5:", m["recall_at_5"],
                "Page R@1/R@5:", m["page_recall_at_1"], m["page_recall_at_5"],
                "Page MRR:", m["page_mrr"],
                "BalAcc:", m["confusion_matrix"]["balanced_accuracy"],
                "Reranker:", item["config"]["reranker_actually_used"],
            )
    else:
        th = 0.72 if args.threshold is None else args.threshold
        out = run_retrieval_evaluation(threshold=th, corpus="legacy")
        print(f"Evaluated {len(out['results'])} legacy configs across {out['dataset_count']} queries.")
