# Resume Evidence — Verified Project Work

**Verification date:** 2026-12-05. Counts below are from offline test runs against the integrated branch checkouts. Optional live Groq tests were disabled; no cloud requests were made for these test runs.

## WeatherGPT

- **Repository / path:** [Portfolio repository](https://github.com/Venkat-Manoj/venkat-manoj.github.io/tree/integration/resume-portfolio-2026-12/projects/WeatherGPT), `projects/WeatherGPT/`.
- **Integration branch:** `integration/resume-portfolio-2026-12`; WeatherGPT source integration merge `42fece5`; portfolio documentation commit `35ebf2934af0ab91dee90a5c61a9de065ee07c37`.
- **Contribution:** FastAPI weather application with Open-Meteo forecast integration, TTL caching, retries, rate limiting and response-grounding validation; separate historical rainfall modeling pipeline with causal tabular features, a 24-hour PyTorch LSTM and MLflow tracking.
- **Verified held-out results:** Sequence-aligned comparison (`n=3,913`, positives `1,342`): HistGradientBoosting F1 `0.7901`, ROC-AUC `0.9339`, PR-AUC `0.8730`, Brier `0.0993`, ECE `0.0259`; LSTM F1 `0.7982`, ROC-AUC `0.9362`, PR-AUC `0.8739`, Brier `0.1184`, ECE `0.1705`. Three MLflow runs are recorded as `FINISHED` in the committed verification report.
- **Checks run:** Backend offline pytest: **25 passed, 1 skipped**; Python compilation passed; frontend JavaScript syntax passed. The skip was the disabled optional live Groq test.
- **Limits:** LSTM raw probabilities are less calibrated than HGB; this historical single-city experiment does not power live forecasts. The live app and historical ML experiment are separate.

## IP-SAKTI Sahayak

- **Repository / path:** [Portfolio repository](https://github.com/Venkat-Manoj/venkat-manoj.github.io/tree/integration/resume-portfolio-2026-12/projects/IP-SAKTI-Sahayak), `projects/IP-SAKTI-Sahayak/`.
- **Integration branch:** `integration/resume-portfolio-2026-12`; official-corpus integration merge `648dc47`; portfolio/documentation commit `35ebf2934af0ab91dee90a5c61a9de065ee07c37`.
- **Contribution:** Document-grounded research assistant over nine official statutory/regulatory PDFs and 1,069 chunks; hybrid dense/BM25 RRF, optional CrossEncoder reranking, split-aware refusal evaluation and claim-level citation integrity checks.
- **Verified evaluation:** Official benchmark has 78 queries (`dev=14`, `val=24`, held-out `test=40`) with a leak-free check. Hybrid RRF test Doc MRR `0.8810`; CrossEncoder run Page Recall@1 `0.4643` (baseline hybrid `0.3333`), Page Recall@5 `0.7976`, at `142.717 s` for 40 test queries (`3,567.93 ms/query`, including warm-up). Manual audit: **20/32 supported, 9/32 partially supported, 3/32 unsupported**. Citation integrity is not factual correctness.
- **Checks run:** Offline pytest: **25 passed, 2 skipped**; Python compilation passed; frontend JavaScript syntax passed. The skips were optional live Groq coverage.
- **Limits:** Educational research tool, not legal advice or a legal-accuracy guarantee. CrossEncoder latency is high on the measured CPU host. The manual audit found unsupported and partially supported generated claims.

## Zepto Data & AI Platform

- **Repository:** [Zepto main branch](https://github.com/Venkat-Manoj/zepto-capstone/tree/main).
- **Merged into main:** Zepto PR #2, merge commit `958bdbd0b3b07efcec88f64d45c17f4d8d6fb79f`. The PCA/K-Means source commit was cherry-picked with provenance as `a9f754b`.
- **Contribution:** Existing data pipeline and Titanic EDA/supervised modeling retained, including stratified 80/20 split, train-only preprocessing, 5-fold `GridSearchCV` with 12 parameter combinations and MLflow tracking; added PCA + K-Means exploratory analysis and tracking.
- **Verified results:** Best grid-search CV F1 `0.7436`, OOB `0.8301`, held-out test F1 `0.7069`, ROC-AUC `0.8465`. Catalogue experiment: 69 Books to Scrape demo items, three PCA components retain `92.80%` variance, `k=6` silhouette `0.3852`; five MLflow runs are recorded in the verification report.
- **Checks run:** Analytics pytest: **4 passed**; Python compilation passed.
- **Limits:** Books to Scrape is a small demonstration catalogue whose prices and ratings are randomly assigned. Clusters are exploratory, not commercial segmentation.

## ModelGate

- **Repository:** [ModelGate](https://github.com/Venkat-Manoj/ModelGate), public `main` at `750b6ef936ab6057d4c1a8e8a3ab70c8316a3e7d` when inspected. This repository was not modified.
- **Contribution:** FastAPI OpenAI-style gateway with provider routing, bounded retries, timeouts, circuit breaking, one-hop fallback, authentication, rate limiting, Prometheus metrics and metadata-only SQLite audit logging.
- **Checks run:** Offline pytest: **25 passed**.
- **Limits:** Local MVP. Streaming is unsupported; Docker runtime and production deployment are unverified.

## Portfolio status

The portfolio website adds ModelGate, points WeatherGPT/IP-SAKTI links at their intended post-merge `main` paths, updates evidence-backed skills and descriptions, and records the verified NodeGrid AI runner-up achievement. Zepto is merged into `main` through PR #2. The Portfolio integration remains under open PR #1 at head `a35e5c780ce266753de14d9ff0430043354cff4c`; it has not been merged or deployed. JARVIS remains private and ongoing; ThermoGrid AI remains a concept/prototype.
