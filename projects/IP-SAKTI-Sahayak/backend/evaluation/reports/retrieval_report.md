# IP-SAKTI Sahayak — Retrieval Evaluation Report

- **Generated (UTC):** 2026-12-04T11:57:20.650693+00:00
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Dataset:** `36` curated queries (27 answerable, 9 out-of-scope/insufficient-evidence)
- **Relevance Cosine-Distance Threshold Evaluated:** `0.55`
- **Platform / Python:** Windows-11-10.0.26300-SP0 · Python 3.13.13

## Retrieval Baseline & Chunking Comparison

| Configuration | Chunks | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | Refusal Acc | Reranker Used | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Baseline A — Dense (MiniLM-L6-v2, 1100/160) | 6 | 0.7778 | 0.9259 | 0.9815 | 0.9148 | 0.9216 | 0.5556 | No (fallback/off) | 5.804 |
| Baseline B — BM25 Lexical (1100/160) | 6 | 0.8704 | 1.0000 | 1.0000 | 0.9815 | 0.9863 | 0.5556 | No (fallback/off) | 0.51 |
| Improved C — Hybrid RRF (Dense + BM25, 1100/160) | 6 | 0.8519 | 0.9815 | 1.0000 | 0.9568 | 0.9704 | 0.5556 | No (fallback/off) | 0.488 |
| Chunk Variant D — Hybrid RRF (220/40) | 12 | 0.8889 | 0.9630 | 1.0000 | 0.9815 | 0.9825 | 0.5556 | No (fallback/off) | 0.608 |
| Optional E — Hybrid RRF + CrossEncoder (1100/160) | 6 | 0.8519 | 0.9815 | 1.0000 | 0.9568 | 0.9704 | 0.5556 | No (fallback/off) | 0.963 |

## Cosine-Distance Threshold Calibration (Hybrid 1100/160)

- **Answerable best-distance range:** `[0.0436, 0.5073]`
- **Unanswerable best-distance range:** `[0.3426, 0.9885]`
- **Recommended calibrated threshold:** `0.45` (balanced accuracy `0.7963`)

| Cosine Distance Threshold | Answerable Pass Rate | Unanswerable Refusal Acc | Balanced Accuracy |
|---:|---:|---:|---:|
| 0.45 | 0.8148 | 0.7778 | 0.7963 |
| 0.50 | 0.9259 | 0.6667 | 0.7963 |
| 0.55 | 1.0000 | 0.5556 | 0.7778 |
| 0.60 | 1.0000 | 0.5556 | 0.7778 |
| 0.65 | 1.0000 | 0.5556 | 0.7778 |
| 0.70 | 1.0000 | 0.5556 | 0.7778 |
| 0.75 | 1.0000 | 0.5556 | 0.7778 |
| 0.80 | 1.0000 | 0.5556 | 0.7778 |
| 0.85 | 1.0000 | 0.5556 | 0.7778 |
| 0.90 | 1.0000 | 0.4444 | 0.7222 |
| 0.95 | 1.0000 | 0.2222 | 0.6111 |

## Notes & Corpus Scope

- ChromaDB cosine distance (`1 - cosine_similarity`) is a distance metric where lower means closer; it is not a calibrated probability or confidence percentage.
- All queries are evaluated against the 6 bundled practice-example passages (`DEMO_KNOWLEDGE`). Because each practice passage is ~250–350 characters, `1100/160` produces 6 single-chunk documents while `220/40` splits them into 12 chunks.
- Optional Cross-Encoder reranking only activates when `cross-encoder/ms-marco-MiniLM-L-6-v2` is cached/reachable; otherwise the pipeline safely falls back without reranking.
