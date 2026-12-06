# Project Verification Summary

Updated 2026-12-06. This summary records verified repository and CI state without treating CI as proof of production readiness.

## Selected projects

| Project | Current verified state | Tests and CI | Limits |
|---|---|---|---|
| LedgerForge | Merged into public `main`; current documentation and code commit `20f11f2e5715514e8b09385493509fc5c931b688`. | Actions [run #47617064880](https://github.com/Venkat-Manoj/LedgerForge/actions/runs/47617064880): 9 passed, including all 6 PostgreSQL Testcontainers tests; 0 failures/errors/skips. | Full local Docker Compose stack and Kafka/Redis/monitoring operations were not independently verified. Educational prototype only. |
| IP-SAKTI Sahayak | Source and evaluation available in Portfolio `main`. | Local backend suite: 25 passed, 2 skipped (optional live-provider checks). | Retrieval scores do not certify answer quality; manual citation audit found support errors. Educational research tool, not legal advice. |
| ModelGate | PR #1 merged at `0bbee02c55388c9759d5ebb2c42eefcea7b859b0`. | 33 offline tests; PR Actions [run #47619728764](https://github.com/Venkat-Manoj/ModelGate/actions/runs/47619728764), Python 3.11 and 3.13; post-merge [run #47620372201](https://github.com/Venkat-Manoj/ModelGate/actions/runs/47620372201): success. | No live upstream provider, Docker runtime, or production deployment verification. |
| MiniServe | PR #1 merged; `main` default branch at `30c5064f24fa48cbf5ac1858efbc9887904e7100`. | 9 local fake-backend tests; post-merge Actions [run #47620089238](https://github.com/Venkat-Manoj/MiniServe/actions/runs/47620089238): success. | Real Qwen3-0.6B test was a small local smoke test, not a benchmark. No throughput claims. |
| Zepto Data & AI Capstone | PR #2 merged at `958bdbd0b3b07efcec88f64d45c17f4d8d6fb79f`; documentation/license follow-up is on `feature/zepto-ci-validation` at `a2ecd2970c89d38bbd4ef8cef70f3a1df9588104`. | 6 analytics tests passed locally; compile and structure checks passed; follow-up Actions [run #47619801735](https://github.com/Venkat-Manoj/zepto-capstone/actions/runs/47619801735): success. | The coursework catalogue contains randomized demo prices/ratings. Assistant answer generation defaults to deterministic mock text. |

## Portfolio state

Portfolio PR #1 merged at `8a311dbb2c626d18622b9898b83e7e3798916822`. Portfolio PR #2 contains the reordered LedgerForge/MiniServe cards, WeatherGPT model-search code/tests, evidence cleanup, and local tracking-path redaction. It must be merged and Pages deployment verified before claiming these changes are live.

## WeatherGPT checks

Local offline test results: backend **28 passed, 1 skipped** (optional live Groq); ML search/evaluation-lock tests **3 passed**. Earlier analysis reused the historical test period, so it is not a fresh independent holdout. Results do not establish generalization across locations or future years.

## Local verification limits

- IP-SAKTI backend run used no live-provider calls.
- ModelGate mock-load results are local mock-provider observations only; they are not live-provider capacity claims.
- Docker was not available, so ModelGate Docker Compose was not run.
- LedgerForge CI exercised PostgreSQL-backed tests, but the full local Compose stack and supporting Kafka/Redis/monitoring services were not independently tested.
- No project is represented as a production deployment.
