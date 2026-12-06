# Resume Evidence — Selected Projects

Verification snapshot: 2026-12-06. Test counts are kept separate by suite; optional live-provider tests were disabled.

## LedgerForge

[Repository](https://github.com/Venkat-Manoj/LedgerForge) · [main](https://github.com/Venkat-Manoj/LedgerForge/tree/main)

Educational Spring Boot/PostgreSQL ledger prototype using transactional balance updates, idempotency, append-only ledger entries, and an outbox. GitHub Actions run [#47617064880](https://github.com/Venkat-Manoj/LedgerForge/actions/runs/47617064880) passed **9 tests**: 3 API safety tests and 6 PostgreSQL Testcontainers integration tests. Java 21 and PostgreSQL 18.7 were used; the Spring Boot JAR packaged successfully. The full local Docker Compose stack, Kafka, Redis, Prometheus, and Grafana were not independently verified. This is not a banking or payment processor.

## IP-SAKTI Sahayak

[Portfolio main](https://github.com/Venkat-Manoj/venkat-manoj.github.io/tree/main/projects/IP-SAKTI-Sahayak)

Educational legal-document research assistant indexing **9 official documents** into **1,069 chunks**, evaluated on **78 queries**. Reported Page Recall@5 is **0.7976**, macro-averaged across the **28 answerable held-out queries**; queries can have multiple relevant pages. Retrieval quality does not establish answer quality or citation correctness; the manual citation audit found unsupported and partially supported claims. Not legal advice.

## ModelGate

[Repository main](https://github.com/Venkat-Manoj/ModelGate/tree/main) · [PR #1](https://github.com/Venkat-Manoj/ModelGate/pull/1)

FastAPI OpenAI-style gateway with provider routing, bounded retries/timeouts, circuit breaking, fallback, authentication, rate limiting, Prometheus metrics, and metadata-only SQLite audit logs. **33 offline tests passed**; GitHub Actions passed on Python 3.11 and 3.13 in [PR run #47619728764](https://github.com/Venkat-Manoj/ModelGate/actions/runs/47619728764). PR #1 merged; post-merge run [#47620372201](https://github.com/Venkat-Manoj/ModelGate/actions/runs/47620372201) succeeded. No live-provider, Docker runtime, or production deployment verification.

## MiniServe

[Repository main](https://github.com/Venkat-Manoj/MiniServe/tree/main) · [PR #1](https://github.com/Venkat-Manoj/MiniServe/pull/1)

Experimental FastAPI/PyTorch local inference service with bounded scheduling, static micro-batching, per-request SSE, and fake-model tests. **9 tests passed** locally and in post-merge Actions [run #47620089238](https://github.com/Venkat-Manoj/MiniServe/actions/runs/47620089238). The pinned Qwen3-0.6B model was smoke-tested locally on an RTX 5050, but the small sample is not a benchmark; no throughput claims are made. Continuous batching and vLLM comparison are not implemented.

## Zepto Data & AI Capstone (Masai × IIT Patna)

[Repository main](https://github.com/Venkat-Manoj/zepto-capstone/tree/main) · [PR #3](https://github.com/Venkat-Manoj/zepto-capstone/pull/3)

Academic course capstone covering a data pipeline, Titanic analytics, exploratory catalogue clustering, and document retrieval. The default assistant combines retrieval with deterministic mock generation, not a fully LLM-generated answer. Analytics suite: **6 passed** locally; Python compilation and project verification passed. PR #3 merged at `1ec299cc131bb1d2f6570bf991b2d725a28cdec4`; its Actions [run #47620853051](https://github.com/Venkat-Manoj/zepto-capstone/actions/runs/47620853051) succeeded. Books to Scrape prices and ratings are randomized demo values, not real retail data.

## Portfolio-only project: WeatherGPT

[Portfolio main](https://github.com/Venkat-Manoj/venkat-manoj.github.io/tree/main/projects/WeatherGPT)

FastAPI weather application and separate historical rainfall modeling experiments. Local offline tests: backend **28 passed, 1 skipped** (optional live Groq); ML search/evaluation-lock tests **3 passed**. Earlier analyses reused the same historical test period, so it is not a fresh independent holdout. Single-location historical results do not establish future or geographic generalization. The raw source archive was removed after analysis; reports retain provenance/checksum details.

## Resume eligibility notes

The five-project resume order is LedgerForge, IP-SAKTI Sahayak, ModelGate, MiniServe, then Zepto Data & AI Capstone. WeatherGPT remains on the portfolio but is excluded from this resume version. Figures above are project-specific measurements, not production-readiness claims.
