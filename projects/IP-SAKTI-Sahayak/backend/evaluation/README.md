# IP-SAKTI Sahayak — RAG Evaluation Framework

This directory implements a reproducible, deterministic RAG evaluation suite for IP-SAKTI Sahayak.

## Components

- `dataset.json`: Curated evaluation dataset of **36 queries** traceable to the indexed starter corpus (`DEMO_KNOWLEDGE`) plus out-of-scope and insufficient-evidence queries:
  - `patent` (5), `traditional_knowledge_tkdl` (5), `trademark` (4), `abs` (4), `regulatory` (4), `multi_passage` (5), `out_of_scope` (5), `insufficient_evidence` (4).
  - **Dataset coverage note:** Because the starter bundle contains 6 short practice-example passages (~250–350 characters each), the dataset is scoped to 36 genuine, non-repetitive questions rather than padding to 50–100 with synthetic duplicates. Expanding to 50–100+ queries requires ingesting verified official multi-page PDFs following [`../../docs/CORPUS_SOURCES.md`](../../docs/CORPUS_SOURCES.md).
- `baselines.py`: Defines retrieval and chunking configurations (`Dense`, `BM25`, `Hybrid RRF` at `1100/160` and `220/40`, plus optional `CrossEncoder` reranking).
- `metrics.py`: Deterministic metric implementations (`Recall@1`, `Recall@3`, `Recall@5`, `MRR`, `nDCG@5`, `Citation Precision`, `Citation Recall`, `Refusal Accuracy`, and `Lexical Grounding Overlap`).
- `evaluate_retrieval.py`: Runs retrieval comparisons in isolated temporary ChromaDB collections, sweeps cosine-distance thresholds, and writes `reports/retrieval_report.json` and `reports/retrieval_report.md`.
- `evaluate_answers.py`: Evaluates end-to-end citation precision/recall, programmatic citation validation, refusal accuracy, and lexical grounding (offline deterministic mode by default; optional `--live-groq` flag).

## Deterministic vs. Model-Assisted Metrics

- **Deterministic retrieval & citation metrics** (`Recall@K`, `MRR`, `nDCG@5`, `Citation Precision`, `Citation Recall`, `Refusal Accuracy`) compare actual retrieved/cited document IDs against `dataset.json` gold labels without any LLM judge.
- **Lexical grounding overlap** is a surface token-overlap heuristic, **not** an LLM-as-judge or proof of legal accuracy.

## Reproduce Evaluation

From `projects/IP-SAKTI-Sahayak/backend`:

```bash
python evaluation/evaluate_retrieval.py
python evaluation/evaluate_answers.py
```

Optional live Groq evaluation (requires local `.env` with `GROQ_API_KEY`):

```bash
python evaluation/evaluate_answers.py --live-groq
```
