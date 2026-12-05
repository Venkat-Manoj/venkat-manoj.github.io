# IP-SAKTI Sahayak — Official Test End-to-End Answer & Citation Report

- **Generated (UTC):** 2026-12-05T07:23:03.339046+00:00
- **Execution Mode:** Live Groq (`openai/gpt-oss-20b`) + RAG Tool-Calling
- **Corpus / Queries:** `official` (`40` held-out test queries)
- **Retrieval Mode / Reranker / Threshold:** `hybrid` / `True` / `0.42`

## Citation Integrity, Refusal & Grounding Proxy Metrics

| Metric | Measured Score | Evaluation Method & Scope |
|---|---:|---|
| Citation Integrity Pass Rate | 0.9750 | Programmatic strict claim-by-claim ID ↔ (source, page) pairing |
| Citation Precision (Doc-level) | 0.4821 | Deterministic (cited doc IDs vs gold doc IDs) |
| Citation Recall (Doc-level) | 0.5000 | Deterministic (gold doc IDs covered by citations) |
| Overall Unanswerable Refusal Rate | 1.0000 | End-to-end (`mode == 'insufficient-evidence'`) |
| Out-of-Scope Refusal Rate | 1.0000 | End-to-end out-of-scope test queries |
| Insufficient-Evidence Refusal Rate | 1.0000 | Domain-adjacent insufficient-evidence test queries (retriever gate + grounded abstention) |
| Lexical Grounding Overlap | 0.5794 | **Surface token-overlap proxy only** — NOT a factual faithfulness metric; see `claim_audit_report.md` for manual claim verification |

- **Live Groq RAG answered:** `13` · **Retrieval-only fallbacks:** `3`
