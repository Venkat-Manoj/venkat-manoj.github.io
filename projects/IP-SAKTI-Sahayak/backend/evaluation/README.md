# IP-SAKTI Sahayak — RAG Evaluation Framework

This directory implements a reproducible, anti-leakage RAG evaluation suite grounded in official Indian statutory/regulatory PDFs (`docs/corpus_manifest.json`) alongside the legacy 36-query starter practice benchmark.

## Components

- `dataset_official.json`: **78 curated queries** traceable to **9 official Indian statutory/regulatory PDFs** (`docs/corpus_manifest.json`), split strictly with zero `(doc_id, page)` or `passage_group` overlap (`dev=14`, `val=24`, held-out `test=40`: `28` answerable across 7 statutory/query categories, `6` `out_of_scope`, `6` `insufficient_evidence`).
- `dataset.json`: Legacy 36-query starter benchmark over the 6 short `DEMO_KNOWLEDGE` practice-example strings (retained for reference and regression checks).
- `baselines.py`: Retrieval and chunking configurations (`OFFICIAL_BASELINE_CONFIGS`: Dense `1100/160`, BM25 `1100/160`, Hybrid RRF `1100/160`, Hybrid RRF `600/100`, Hybrid RRF + `cross-encoder/ms-marco-MiniLM-L-6-v2` `1100/160`).
- `metrics.py`: Deterministic retrieval (`Recall@K`, `MRR`, `nDCG@5` at both document and `(doc_id, page)` levels), `refusal_confusion_metrics` (`TP/FP/TN/FN`, `balanced_accuracy`, OOS vs. insufficient-evidence refusal rates), `verify_split_integrity`, `citation_precision_recall`, and `lexical_grounding_overlap` (explicitly a surface token-overlap heuristic, **not** factual faithfulness).
- `evaluate_retrieval.py`: Calibrates cosine-distance thresholds **strictly on `val`**, freezes the selected threshold, evaluates the predeclared configurations on held-out `test` in one report run, verifies `reranker_actually_used`, and writes `reports/official_retrieval_report.json` and `reports/official_retrieval_report.md`. The report includes document and page Recall@1/@3/@5, page MRR and nDCG@5.
- `evaluate_answers.py`: Runs end-to-end citation integrity (`strict_claim_pairing`), refusal breakdown, and lexical grounding overlap on held-out `test`, writing `reports/official_answer_report.json` and `reports/official_answer_report.md` (offline by default; `--live-groq` optionally uses local `backend/.env`).
- `claim_audit.json` & `reports/claim_audit_report.md`: Manual claim-level review of **32 factual claims** from live Groq (`openai/gpt-oss-20b`) responses audited against verbatim extracted PDF pages (`supported`, `partially_supported`, `unsupported`).

## Reproduce Evaluation

From `projects/IP-SAKTI-Sahayak/backend` (after `python scripts/acquire_and_ingest_corpus.py`):

```bash
python evaluation/evaluate_retrieval.py --corpus official
python evaluation/evaluate_answers.py --corpus official --use-reranker
```

Optional live Groq evaluation (requires local `.env` with `GROQ_API_KEY`):

```bash
python evaluation/evaluate_answers.py --corpus official --live-groq --use-reranker
```

The official benchmark records per-query source, page and supporting passage anchors
for answerable items. The accompanying corpus manifest records document provenance
and checksums. Negative controls are labeled as `out_of_scope` or
`insufficient_evidence`; these labels measure the benchmark author's scope/evidence
judgment and do not prove that no relevant authority exists outside the indexed
corpus. Raw official PDFs and generated Chroma indexes are not committed. Before a
new benchmark run, acquire the corpus from the manifest and verify hashes. Do not
change or tune against the held-out `test` split.
