# Resume Evidence — Verified Project Work

**Verification date:** 2026-12-06 for WeatherGPT and IP-SAKTI. Their offline test runs used no live Groq requests. Other project entries retain their previously recorded verification dates.

## WeatherGPT

- **Repository / path:** [Portfolio PR #2 branch](https://github.com/Venkat-Manoj/venkat-manoj.github.io/tree/feature/portfolio-ledgerforge-miniserve/projects/WeatherGPT), `projects/WeatherGPT/`. PR #2 is open and unmerged.
- **Contribution:** FastAPI weather application with Open-Meteo forecast integration, TTL caching, retries, rate limiting and response-grounding validation; separate historical rainfall modeling pipeline with causal tabular features, a 24-hour PyTorch LSTM and MLflow tracking.
- **Verified held-out results:** Sequence-aligned comparison (`n=3,913`, positives `1,342`): HistGradientBoosting F1 `0.7901`, ROC-AUC `0.9339`, PR-AUC `0.8730`, Brier `0.0993`, ECE `0.0259`; LSTM F1 `0.7982`, ROC-AUC `0.9362`, PR-AUC `0.8739`, Brier `0.1184`, ECE `0.1705`. Three MLflow runs are recorded as `FINISHED` in the committed verification report.
- **Checks run:** Current PR-head GitHub Actions run [#47552537764](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/runs/47552537764) passed: backend offline pytest **28 passed, 1 skipped** (optional live Groq), ML search/evaluation-lock tests **3 passed**, compileall and frontend JavaScript syntax passed. Local offline checks: **28 passed** in the backend suite and **3 passed** in the ML suite; the optional live test was deliberately deselected.
- **Additional model-selection study:** A six-candidate LSTM parameter search used training/validation data only. It selected hidden size 96, two layers, dropout 0.2, learning rate 0.001 and batch size 64; validation F1 was 0.6925. A separate one-time evaluation reported F1 0.8018, PR-AUC 0.8625, Brier 0.1173 and ECE 0.1377 on 3,913 sequences (1,342 positives), at threshold 0.60. Three focused selection and one-time-lock tests passed. Full candidate results: [`search report`](projects/WeatherGPT/ml/reports/lstm_hyperparameter_search.md); post-tuning test details: [`one-time evaluation`](projects/WeatherGPT/ml/reports/lstm_selected_config_test_once.md).
- **Limits:** The exact chronological test period was reused in prior baseline and multi-seed reports, so it is not a fresh independent holdout. This single-city period does not establish generalization. The raw archive data was removed after the study; reports record its checksum and source.
- **Limits:** LSTM raw probabilities are less calibrated than HGB; this historical single-city experiment does not power live forecasts. The live app and historical ML experiment are separate.

## IP-SAKTI Sahayak

- **Repository / path:** [Portfolio main branch](https://github.com/Venkat-Manoj/venkat-manoj.github.io/tree/main/projects/IP-SAKTI-Sahayak), `projects/IP-SAKTI-Sahayak/`. The project was merged through Portfolio PR #1; PR #2 does not change its source.
- **Contribution:** Document-grounded research assistant over nine official statutory/regulatory PDFs and 1,069 chunks; hybrid dense/BM25 RRF, optional CrossEncoder reranking, split-aware refusal evaluation and claim-level citation integrity checks.
- **Verified evaluation:** Official benchmark has 78 queries (`dev=14`, `val=24`, held-out `test=40`) with a leak-free check. In the official report, Hybrid RRF had the strongest document MRR (`0.8810`), while BM25 had the strongest page MRR (`0.6560`). CrossEncoder Page Recall@1 was `0.4643` and Page Recall@5 `0.7976`, at `142.717 s` total (`3,567.93 ms/query`, including warm-up). Manual audit: **20/32 supported, 9/32 partially supported, 3/32 unsupported**. Citation integrity is not factual correctness.
- **Checks run:** GitHub Actions run [#47518036732](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/runs/47518036732) passed at the merged PR #1 project revision: **25 passed, 2 skipped**; both skips were optional live Groq tests. Python compilation and frontend JavaScript syntax passed. A local offline run yielded 25 passed, 1 skipped, 1 live test deliberately deselected.
- **Limits:** Educational research tool, not legal advice or a legal-accuracy guarantee. CrossEncoder latency is high on the measured CPU host. The manual audit found unsupported and partially supported generated claims.

## Zepto Data & AI Platform

- **Repository:** [Zepto main branch](https://github.com/Venkat-Manoj/zepto-capstone/tree/main).
- **Merged into main:** Zepto PR #2, merge commit `958bdbd0b3b07efcec88f64d45c17f4d8d6fb79f`. The PCA/K-Means source commit was cherry-picked with provenance as `a9f754b`.
- **Contribution:** Existing data pipeline and Titanic EDA/supervised modeling retained, including stratified 80/20 split, train-only preprocessing, 5-fold `GridSearchCV` with 12 parameter combinations and MLflow tracking; added PCA + K-Means exploratory analysis and tracking.
- **Verified results:** Best grid-search CV F1 `0.7436`, OOB `0.8301`, held-out test F1 `0.7069`, ROC-AUC `0.8465`. Catalogue experiment: 69 Books to Scrape demo items, three PCA components retain `92.80%` variance, `k=6` silhouette `0.3852`; five MLflow runs are recorded in the verification report.
- **Checks run:** Analytics pytest: **6 passed**; project verification, Python compilation, and diff checks passed. GitHub Actions run [#47549344674](https://github.com/Venkat-Manoj/zepto-capstone/actions/runs/47549344674) passed on `feature/zepto-ci-validation`.
- **Limits:** Books to Scrape is a small demonstration catalogue whose prices and ratings are randomly assigned. Clusters are exploratory, not commercial segmentation.

## ModelGate

- **Repository / branch:** [ModelGate feature branch](https://github.com/Venkat-Manoj/ModelGate/tree/feature/modelgate-production-readiness), commit `eae99512ec4324b186cd96695e01b9b56aaf5040`.
- **Contribution:** FastAPI OpenAI-style gateway with provider routing, bounded retries, timeouts, circuit breaking, one-hop fallback, authentication, rate limiting, Prometheus metrics and metadata-only SQLite audit logging.
- **Checks run:** Offline pytest: **33 passed**; compilation and configuration checks passed.
- **Limits:** Local MVP. Streaming is unsupported; Docker runtime and production deployment are unverified.

## LedgerForge

- **Repository:** [LedgerForge](https://github.com/Venkat-Manoj/LedgerForge), public; branch `feature/ledgerforge-initial`, commit `1cc87e282b81690c15c0a9fabd39c132a3417456`.
- **Contribution:** Educational Spring Boot ledger service with PostgreSQL transactions, sorted account row locks, idempotency keys, database-enforced nonnegative balances, append-only ledger entries, transactional outbox, and idempotent event consumer.
- **Checks run:** `mvn -B verify` completed with `BUILD SUCCESS`; API safety tests **3 passed**. All **6** Testcontainers PostgreSQL integration tests were skipped because Docker is unavailable.
- **Limits:** Full database correctness, Kafka recovery, Docker Compose and k6 performance have not been verified locally. No performance numbers are claimed; this is not a payment processor.

## MiniServe

- **Repository:** [MiniServe](https://github.com/Venkat-Manoj/MiniServe), public; branch `feature/miniserve-initial`, commit `f0f03058887c5abd797cc2e12ce23e97fd3e6484`.
- **Contribution:** Experimental local FastAPI/PyTorch inference service with bounded asynchronous scheduling, serial and static micro-batch modes, Server-Sent Events in per-request mode, Prometheus metrics and a deterministic fake backend for tests.
- **Verified model run:** `Qwen/Qwen3-0.6B` pinned at `c1899de289a04d12100db370d81485cdf75e47ca`; PyTorch `2.15.0+cu132`, Transformers `4.57.6`, CUDA on an NVIDIA RTX 5050. The actual ASGI readiness and generation routes returned HTTP 200; one 24-token request took **20.55 seconds**.
- **Smoke study:** Two requests per mode/concurrency, 12-token cap; 4/4 sweeps succeeded with no errors. Static concurrency 2 observed batch size 2. First decoded text chunk was `537 ms` (not token-level TTFT); peak allocated CUDA memory `1,236,872,704 bytes`. The sample is too small for performance conclusions.
- **Streamed API check:** One offline HTTP request returned 200 on the pinned model and CUDA device. The first non-empty text event arrived in **5.94 seconds**, and the final event in **12.79 seconds**. This is one event-latency observation, not a token-level TTFT distribution.
- **Checks run:** **9 passed** in the project `.venv`; editable installation, `compileall`, and diff checks passed. The initial CI run failed at editable package discovery; after the packaging fix, Actions runs [#47550271835](https://github.com/Venkat-Manoj/MiniServe/actions/runs/47550271835) and [#47552219308](https://github.com/Venkat-Manoj/MiniServe/actions/runs/47552219308) passed.
- **Limits:** Continuous batching, vLLM comparison and quality comparison are not implemented. Static-batch streaming is rejected. A longer benchmark was stopped before producing results; do not present the smoke values as a representative benchmark.

## JARVIS

- **Status:** Private, ongoing local project; no source changes were made in this portfolio batch.
- **Checks run:** Isolated full suite **351 passed, 0 failed, 0 errors, 2 skipped**; focused security suite **115 passed, 2 skipped**.
- **Limits:** These test results are not a security certification. Python cannot safely terminate a synchronous tool-handler thread that never returns.

## Portfolio status

Portfolio PR #1 is merged into `main` at `8a311dbb2c626d18622b9898b83e7e3798916822`; its latest checked workflow run #47518036828 succeeded with one Node.js deprecation warning. Zepto PR #2 is merged at `958bdbd0b3b07efcec88f64d45c17f4d8d6fb79f`. The LedgerForge and MiniServe repositories are public. Portfolio updates are in [PR #2](https://github.com/Venkat-Manoj/venkat-manoj.github.io/pull/2) from `feature/portfolio-ledgerforge-miniserve`; the PR is open and unmerged. WeatherGPT CI passed for implementation commit `987e3ba779cab4ea0b1d72e96d3e75ce9e31d5af` in run [#47551656229](https://github.com/Venkat-Manoj/venkat-manoj.github.io/actions/runs/47551656229) passed. The public site responded HTTP 200, but the new cards/resume are not yet in its served content. JARVIS remains private and ongoing; ThermoGrid AI remains a concept/prototype.
