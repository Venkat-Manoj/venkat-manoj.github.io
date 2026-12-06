# IP-SAKTI Sahayak — Official Statutory Corpus Retrieval & Refusal Report

- **Generated (UTC):** 2026-12-05T07:12:18.494079+00:00
- **Corpus:** 9 authoritative Indian statutory/regulatory PDFs (`docs/corpus_manifest.json`)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Cross-Encoder Model (when enabled):** `cross-encoder/ms-marco-MiniLM-L-6-v2` (`sentence-transformers 5.7.0`)
- **Dataset Splits:** `78` total (`dev=14`, `val=24`, held-out `test=40`: 28 answerable, 6 out-of-scope, 6 insufficient-evidence)
- **Anti-Leakage Check:** `leak_free=True` (zero shared `(doc_id, page)` or `passage_group` across splits)
- **Platform / Python:** Windows-11-10.0.26300-SP0 · Python 3.13.13

## Held-Out Test Set Retrieval Comparison (top_k=5)

| Configuration | Chunks | Doc R@1 | Doc R@5 | Doc MRR | Page R@1 | Page R@5 | Page MRR | Page nDCG@5 | Reranker Used | Test Time (s) | Mean ms/q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Baseline A — Dense (MiniLM-L6-v2, 1100/160) | 1069 | 0.7143 | 0.8929 | 0.7976 | 0.2500 | 0.5476 | 0.3554 | 0.3966 | No | 4.458 | 111.45 |
| Baseline B — BM25 Lexical (1100/160) | 1069 | 0.7857 | 0.9643 | 0.8601 | 0.5357 | 0.7857 | 0.6560 | 0.6886 | No | 5.416 | 135.4 |
| Improved C — Hybrid RRF (Dense + BM25, 1100/160) | 1069 | 0.8214 | 0.9643 | 0.8810 | 0.3333 | 0.7619 | 0.5327 | 0.5788 | No | 5.001 | 125.03 |
| Chunk Variant D — Hybrid RRF (600/100) | 1898 | 0.7857 | 0.9286 | 0.8512 | 0.3571 | 0.7857 | 0.5071 | 0.5751 | No | 4.995 | 124.88 |
| Reranked E — Hybrid RRF + CrossEncoder (1100/160) | 1069 | 0.7857 | 0.9286 | 0.8452 | 0.4643 | 0.7976 | 0.6161 | 0.6430 | Yes (`cross-encoder/ms-marco-MiniLM-L-6-v2`) | 142.717 | 3567.93 |

Page Recall@5 is macro-averaged across the 28 answerable held-out test queries. Per query, it is the fraction of relevant document-page pairs retrieved in the top five; multiple pages can be relevant to one query.

## Val-Calibrated Thresholds & Held-Out Test Refusal Performance

Thresholds were tuned strictly on `val` (24 queries) and **frozen** before evaluating `test` (40 queries).

| Configuration | Val Thresh | Test TP | Test FP | Test TN | Test FN | Recall | Specificity | Precision | Bal. Acc | OOS Refusal | Insuff. Ev. Refusal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline A — Dense (MiniLM-L6-v2, 1100/160) | 0.42 | 27 | 2 | 10 | 1 | 0.9643 | 0.8333 | 0.9310 | 0.8988 | 1.0000 | 0.6667 |
| Baseline B — BM25 Lexical (1100/160) | 0.40 | 22 | 0 | 12 | 6 | 0.7857 | 1.0000 | 1.0000 | 0.8929 | 1.0000 | 1.0000 |
| Improved C — Hybrid RRF (Dense + BM25, 1100/160) | 0.42 | 27 | 2 | 10 | 1 | 0.9643 | 0.8333 | 0.9310 | 0.8988 | 1.0000 | 0.6667 |
| Chunk Variant D — Hybrid RRF (600/100) | 0.40 | 27 | 2 | 10 | 1 | 0.9643 | 0.8333 | 0.9310 | 0.8988 | 1.0000 | 0.6667 |
| Reranked E — Hybrid RRF + CrossEncoder (1100/160) | 0.42 | 27 | 2 | 10 | 1 | 0.9643 | 0.8333 | 0.9310 | 0.8988 | 1.0000 | 0.6667 |

## Validation Calibration Sweep (Hybrid RRF 1100/160)

- **Val answerable distance range:** `[0.2015, 0.3625]`
- **Val out-of-scope distance range:** `[0.5506, 0.7493]`
- **Val insufficient-evidence distance range:** `[0.3255, 0.4767]`
- **Selected val threshold:** `0.42` (val balanced accuracy `0.8750`)

## Notes & Honest Error Analysis

- ChromaDB cosine distance (`1 - cosine_similarity`) is a geometric distance where lower means closer; it is not a probability or confidence percentage.
- Out-of-scope negatives (non-IP/non-Ayurveda domains) separate cleanly via cosine distance, whereas **domain-adjacent insufficient-evidence negatives** (e.g., Patents Rules Form 27 / Rule 29A or Designs Act fees) share legal terminology with the indexed statutes and account for the reported false acceptances (`FP`). This motivates combining retrieval thresholds with strict prompt-level/structured-output abstention when retrieved statutes do not contain the asked fact.
