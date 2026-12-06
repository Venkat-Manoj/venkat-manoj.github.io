# Venkat Manoj — Portfolio

Portfolio source and evidence for backend engineering, applied AI/ML, retrieval, and model-serving work.

## Featured work

- **[LedgerForge](https://github.com/Venkat-Manoj/LedgerForge)** — educational Spring Boot ledger prototype. GitHub Actions run #7 passed 9 tests, including 6 PostgreSQL Testcontainers integration tests. The full local Docker Compose stack has not been verified.
- **[MiniServe](https://github.com/Venkat-Manoj/MiniServe/tree/main)** — experimental local inference service with bounded static batching and per-request SSE. Its 9 deterministic fake-backend tests pass; a small Qwen3-0.6B local smoke study is not a production benchmark.
- **WeatherGPT** — live-data weather application plus a separate historical rainfall ML experiment. The historical test period was reused in earlier analyses and is not a fresh independent holdout.
- **IP-SAKTI Sahayak** — educational research assistant over official legal documents. Retrieval and citation evaluations have documented limitations; it is not legal advice.
- **Zepto Data & AI Capstone** — Masai × IIT Patna course project. The assistant uses document retrieval and deterministic mock generation; catalogue prices and ratings are randomized demo data.
- **ModelGate** — local OpenAI-style API gateway MVP. It is not deployed; live-provider and Docker runtime verification remain outstanding.
- **JARVIS** and **ThermoGrid AI** remain private ongoing work and a concept/prototype.

## Release status

- **MiniServe:** PR #1 is merged. Default branch is `main`; merge commit `30c5064f24fa48cbf5ac1858efbc9887904e7100`. Post-merge Actions [run #47620089238](https://github.com/Venkat-Manoj/MiniServe/actions/runs/47620089238) succeeded.
- **ModelGate:** PR #1 is merged at `0bbee02c55388c9759d5ebb2c42eefcea7b859b0`. Post-merge Actions [run #47620372201](https://github.com/Venkat-Manoj/ModelGate/actions/runs/47620372201) succeeded.
- **Zepto:** PR #2 merged at `958bdbd0b3b07efcec88f64d45c17f4d8d6fb79f`. Follow-up README, license, and tracking-path cleanup merged through [PR #3](https://github.com/Venkat-Manoj/zepto-capstone/pull/3) at `1ec299cc131bb1d2f6570bf991b2d725a28cdec4`; its pull-request Actions [run #47620853051](https://github.com/Venkat-Manoj/zepto-capstone/actions/runs/47620853051) succeeded.
- **Portfolio:** PR #1 merged at `8a311dbb2c626d18622b9898b83e7e3798916822`. PR #2 merged at `df73011cc6759b685d72757d795a4e2e33f54443`; the live site now returns HTTP 200 and includes the LedgerForge and MiniServe cards.

## Evidence and resume

- [Resume evidence](docs/evidence/RESUME_EVIDENCE.md)
- [Verification summary](docs/evidence/MASTER_VERIFICATION_REPORT.md)
- [Release record](docs/evidence/FINAL_MERGE_REPORT.md)
- [One-page resume PDF](resume/Venkat_Manoj_Resume.pdf)
- [Editable resume DOCX](resume/Venkat_Manoj_Resume.docx)
