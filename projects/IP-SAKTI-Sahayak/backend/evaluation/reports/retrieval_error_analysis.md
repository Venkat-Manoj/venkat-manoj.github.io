# IP-SAKTI Sahayak — Retrieval Error Analysis (Official Statutory Corpus)

This report documents a diagnostic error analysis of retrieval and page-level localization on the IP-SAKTI Sahayak official Indian statutory/regulatory evaluation benchmark. All counts, metrics, rankings, and query-level outcomes are derived directly from [`official_retrieval_report.json`](./official_retrieval_report.json), [`official_retrieval_report.md`](./official_retrieval_report.md), and [`dataset_official.json`](../dataset_official.json), evaluated by [`evaluate_retrieval.py`](../evaluate_retrieval.py).

## 1. Evaluation Scope and Methodology

- **Benchmark dataset:** `ip-sakti-official-statutes-v1` ([`dataset_official.json`](../dataset_official.json)), comprising **78 total evaluation queries** across **9 authoritative Indian statutory/regulatory PDFs** listed in [`docs/corpus_manifest.json`](../../../docs/corpus_manifest.json).
- **Split structure (anti-leakage verified):**
  - **Development (`dev`):** 14 queries
  - **Validation (`val`):** 24 queries (used strictly for cosine-distance threshold calibration, then frozen)
  - **Held-out test (`test`):** 40 queries — **28 answerable queries** across 7 categories, 6 `out_of_scope` negatives, and 6 `insufficient_evidence` negatives
  - **Leakage check:** `leak_free=True` (zero shared `(doc_id, page)` anchors or `passage_group` identifiers across `dev`, `val`, and `test`; `max_val_test_content_jaccard=0.3`).
- **Indexing and retrieval setup:**
  - **Chunking:** Fixed character-window splitting via `chunk_text` in [`app/knowledge.py`](../../app/knowledge.py), yielding **1,069 chunks** under the default `1100` character size / `160` character overlap setting (and `1,898` chunks under the `600/100` variant).
  - **Embeddings & lexical index:** `sentence-transformers/all-MiniLM-L6-v2` cosine similarity in ChromaDB and Okapi BM25 (`k1=1.5, b=0.75`) in [`app/retrieval.py`](../../app/retrieval.py).
  - **Hybrid fusion & reranking:** Reciprocal Rank Fusion (`k=60`) over dense and BM25 candidates with candidate pool `pool_k = min(count, max(top_k * 2, 12))` (`12` chunks at `top_k=5`), optionally reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` (`sentence-transformers 5.7.0`).
- **Primary metric analyzed:** **Page Recall@5** (`pair_recall_at_5` in [`metrics.py`](../metrics.py)), which measures the fraction of expected `(doc_id, page)` gold anchors retrieved within the top 5 deduplicated `(doc_id, page)` pairs per query, macro-averaged across the **28 answerable held-out test queries**.

### Reproducibility

From `projects/IP-SAKTI-Sahayak/backend` (see [`evaluation/README.md`](../README.md)):

```bash
python scripts/acquire_and_ingest_corpus.py
python evaluation/evaluate_retrieval.py --corpus official
```

This generates [`official_retrieval_report.json`](./official_retrieval_report.json) and [`official_retrieval_report.md`](./official_retrieval_report.md) without modifying the frozen dataset splits.

---

## 2. Retrieval Configuration Comparison (Held-Out Test Set, `n=28` Answerable Queries)

The primary comparison below focuses on **Mean page Recall@5** and **zero-recall queries** (answerable queries with `page_recall_at_5 == 0.0`), alongside supporting document-level, rank-sensitive, and latency metrics from [`official_retrieval_report.json`](./official_retrieval_report.json):

| Configuration | Chunks | Mean page Recall@5 | Zero-recall queries | Doc R@1 | Doc R@5 | Doc MRR | Page R@1 | Page MRR | Page nDCG@5 | Mean latency (ms/q) | Test time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense MiniLM (`1100/160`) | 1,069 | **0.5476** | **12/28** | 0.7143 | 0.8929 | 0.7976 | 0.2500 | 0.3554 | 0.3966 | 111.45 | 4.458 |
| BM25 (`1100/160`) | 1,069 | **0.7857** | **6/28** | 0.7857 | 0.9643 | 0.8601 | 0.5357 | 0.6560 | 0.6886 | 135.40 | 5.416 |
| Hybrid RRF (`1100/160`) | 1,069 | **0.7619** | **6/28** | 0.8214 | 0.9643 | 0.8810 | 0.3333 | 0.5327 | 0.5788 | 125.03 | 5.001 |
| Hybrid RRF 600/100 | 1,898 | **0.7857** | **6/28** | 0.7857 | 0.9286 | 0.8512 | 0.3571 | 0.5071 | 0.5751 | 124.88 | 4.995 |
| Hybrid RRF + CrossEncoder (`1100/160`) | 1,069 | **0.7976** | **5/28** | 0.7857 | 0.9286 | 0.8452 | 0.4643 | 0.6161 | 0.6430 | 3,567.93 | 142.717 |

*Note on `mean latency (ms/q)` and `test time (s)`:* Timings in [`official_retrieval_report.json`](./official_retrieval_report.json) are measured across all 40 held-out test queries (28 answerable + 12 unanswerable).

### Interpretation: Marginal Recall Gain vs. Latency and Rank-Order Trade-offs

- **Not an unconditional improvement:** While **Hybrid RRF + CrossEncoder** achieved the highest mean page Recall@5 (**0.7976**) and fewest zero-recall queries (**5/28**), its improvement over standalone **BM25** (**0.7857**, **6/28** zero-recall) was only **+0.0119** absolute.
- **Severe latency overhead:** CrossEncoder reranking averaged **3,567.93 ms/query** (`142.717 s` total) versus **135.40 ms/query** (`5.416 s` total) for BM25 — roughly **26.3x slower** per query on CPU.
- **Rank-1 and document-level regressions relative to BM25:** Compared against BM25, the CrossEncoder configuration had lower **Page R@1** (`0.4643` vs. `0.5357`, `-0.0714`), lower **Page MRR** (`0.6161` vs. `0.6560`, `-0.0399`), lower **Page nDCG@5** (`0.6430` vs. `0.6886`, `-0.0456`), and lower **Doc R@5** (`0.9286` vs. `0.9643`, `-0.0357`).
- **Why Hybrid RRF + CrossEncoder scored 0.7976:** Under CrossEncoder, 22 of 28 queries achieved `1.0000` page Recall@5, 1 multi-passage query (`OQ66`, requiring pages 179, 553, and 554 of `doc_62bc0d8fd5f9d0c6`) achieved `0.3333` (retrieving only page 179), and 5 queries scored `0.0000`: `(22 + 1/3) / 28 = 0.7976`. By comparison, BM25 scored `1.0000` on `OQ66` (`22 / 28 = 0.7857`) and missed `OQ42` instead of `OQ45`.

---

## 3. Error Analysis Under the CrossEncoder Configuration

Under **Reranked E — Hybrid RRF + CrossEncoder (`1100/160`)**:

- **5 of 28** answerable held-out queries (`17.9%`) had **zero page Recall@5**: `OQ39`, `OQ40`, `OQ41`, `OQ44`, and `OQ47`.
- **3 of the 4** `patentability_exclusions` queries (`75.0%`) had **zero page Recall@5**: `OQ39`, `OQ44`, and `OQ47` (only `OQ49` succeeded with `Page R@5 = 1.0000`).
- Notably, **all five queries (`OQ39`, `OQ40`, `OQ41`, `OQ44`, `OQ47`) also had zero page Recall@5 across all four non-reranked configurations** (`Dense`, `BM25`, `Hybrid RRF 1100/160`, and `Hybrid RRF 600/100`), indicating a structural retrieval bottleneck rather than an artifact of reranking alone.

### Category-Level Summary (CrossEncoder Configuration)

| Category | Test Queries | Zero-Recall Queries | Mean Page Recall@5 | Mean Doc Recall@5 | Failed Query IDs |
|---|---:|---:|---:|---:|---|
| `patentability_exclusions` | 4 | 3 | 0.2500 | 1.0000 | `OQ39`, `OQ44`, `OQ47` |
| `paraphrased` | 4 | 1 | 0.7500 | 0.7500 | `OQ40` |
| `exact_section_lookup` | 4 | 1 | 0.7500 | 0.7500 | `OQ41` |
| `tk_tkdl_prior_art` | 6 | 0 | 1.0000 | 1.0000 | — |
| `trademarks` | 3 | 0 | 1.0000 | 1.0000 | — |
| `biodiversity_abs` | 5 | 0 | 1.0000 | 1.0000 | — |
| `multi_passage` | 2 | 0 | 0.6667 | 1.0000 | — (`OQ66` partial: 0.3333) |
| **Total** | **28** | **5** | **0.7976** | **0.9286** | **`OQ39`, `OQ40`, `OQ41`, `OQ44`, `OQ47`** |

### Query-Level Error Breakdown (CrossEncoder Top-5)

Document ID reference from [`docs/corpus_manifest.json`](../../../docs/corpus_manifest.json):
- `doc_d57084888c69d70b`: *The Patents Act, 1970 (incorporating all amendments till 01-08-2024)*
- `doc_2bab3cef1b08c071`: *Guidelines for Examination of Ayush Related Inventions, 2025*
- `doc_6e4945840b00a79f`: *Guidelines for Processing of Patent Applications Relating to Traditional Knowledge and Biological Material, 2012*
- `doc_62bc0d8fd5f9d0c6`: *The Drugs and Cosmetics Act, 1940 and Rules, 1945 (Chapter IVA, Rules Part XVI-XIX & Schedule T/TA)*

| Query ID | Category | Query Focus | Expected `(doc_id, page)` | Retrieved `(doc_id, page)` Top-5 Pairs (Rank Order) | Doc R@1 / R@5 | Page R@5 | Observed Failure Pattern |
|---|---|---|---|---|---:|---:|---|
| `OQ39` | `patentability_exclusions` | Section 3(p) exclusion of traditional knowledge | `doc_d57084888c69d70b` **p. 10** | `(doc_6e4945840b00a79f, 2)`, `(doc_2bab3cef1b08c071, 7)`, `(doc_6e4945840b00a79f, 3)`, `(doc_2bab3cef1b08c071, 8)`, `(doc_d57084888c69d70b, 7)` | 0.0 / 1.0 | 0.0 | **Correct source document retrieved, expected page missing.** Patents Act appeared only at rank 5 (`p. 7`, preliminary/definition pages) while TK 2012 and AYUSH 2025 guidelines occupied ranks 1–4. |
| `OQ40` | `paraphrased` | Exclusion of surgical treatments & mere admixtures (Sections 3(e), 3(i)) | `doc_d57084888c69d70b` **p. 10** (2 anchors on p. 10) | `(doc_6e4945840b00a79f, 2)`, `(doc_6e4945840b00a79f, 8)`, `(doc_2bab3cef1b08c071, 19)` | 0.0 / 0.0 | 0.0 | **Expected document and expected page missing.** Paraphrased wording ("herbal ingredients", "surgical treatments") matched TK 2012 and AYUSH 2025 guidelines rather than Patents Act p. 10. |
| `OQ41` | `exact_section_lookup` | Proviso to Section 10(4) biological material disclosure duty | `doc_d57084888c69d70b` **p. 13** | `(doc_2bab3cef1b08c071, 8)`, `(doc_6e4945840b00a79f, 3)`, `(doc_6e4945840b00a79f, 9)`, `(doc_6e4945840b00a79f, 8)` | 0.0 / 0.0 | 0.0 | **Expected document and expected page missing under CrossEncoder.** BM25 (`p. 1`) and Hybrid RRF (`p. 21`) retrieved `doc_d57084888c69d70b` (`Doc R@5=1.0`) while still missing `p. 13`; CrossEncoder demoted the Patents Act chunk out of top-5 in favor of AYUSH/TK guidelines summarizing Section 10(4). |
| `OQ44` | `patentability_exclusions` | Section 64 patent revocation grounds (insufficiency / false suggestion) | `doc_d57084888c69d70b` **p. 35** (2 anchors on p. 35) | `(doc_2bab3cef1b08c071, 8)`, `(doc_d57084888c69d70b, 34)`, `(doc_d57084888c69d70b, 30)`, `(doc_d57084888c69d70b, 27)`, `(doc_d57084888c69d70b, 36)` | 0.0 / 1.0 | 0.0 | **Correct Patents Act document retrieved, expected page missing.** Adjacent pages (`p. 34` and `p. 36`) and nearby sections (`p. 27`, `p. 30`) were retrieved, bracketing `p. 35` without including it. |
| `OQ47` | `patentability_exclusions` | Application of Sections 3(d) and 3(e) in 2025 AYUSH Guidelines | `doc_2bab3cef1b08c071` **p. 7** | `(doc_2bab3cef1b08c071, 5)`, `(doc_62bc0d8fd5f9d0c6, 184)`, `(doc_2bab3cef1b08c071, 18)`, `(doc_62bc0d8fd5f9d0c6, 182)` | 1.0 / 1.0 | 0.0 | **Correct AYUSH guideline document retrieved at rank 1, expected page missing.** Retrieved `p. 5` and `p. 18` of the AYUSH guidelines alongside Drugs & Cosmetics Act pages, missing the Section 3(d)/3(e) breakdown on `p. 7`. |

---

## 4. Key Findings and Limitations

1. **Page-localization failures despite retrieving the correct source document:**
   In `OQ39`, `OQ44`, and `OQ47` (as well as `OQ41` under BM25 and Hybrid RRF), the pipeline identified the right statute or guideline within top-5 (`Doc R@5 = 1.0`) yet missed the exact statutory page. In `OQ44`, the top-5 results included pages `34` and `36` of the Patents Act — immediately before and after the target page `35`. Because chunks are built per page without injecting structural section headers (`Section 3`, `Section 10(4)`, `Section 64`), pages containing general preamble or cross-references frequently outscore the operative statutory subsection page.

2. **Weak retrieval performance on `patentability_exclusions` questions:**
   Three of four `patentability_exclusions` queries (`OQ39`, `OQ44`, `OQ47`) scored zero page Recall@5 across all five evaluated configurations. Statutory patentability provisions (Sections 3(d), 3(e), 3(p), 64) are heavily quoted and paraphrased across secondary examination manuals (TK Guidelines 2012 and AYUSH Guidelines 2025). When a query references traditional knowledge or herbal formulations alongside a Patents Act section, secondary guideline pages compete directly with—and often outrank—the primary statutory page in both lexical and semantic scoring.

3. **Document-level retrieval masks page-level errors:**
   Aggregate `Doc R@5` is high across non-dense methods (`0.9643` for BM25 and Hybrid RRF; `0.9286` for CrossEncoder), which could give an overly optimistic impression if inspected alone. However, `Page R@5` drops to `0.7619–0.7976` and `Page R@1` is only `0.2500–0.5357`. Because IP-SAKTI requires verifiable `(source, page)` citations for legal and regulatory grounding (see also [`claim_audit_report.md`](./claim_audit_report.md)), retrieving the right PDF at the wrong page is still a retrieval failure for downstream answer generation.

4. **CrossEncoder quality-versus-latency trade-off:**
   Adding `cross-encoder/ms-marco-MiniLM-L-6-v2` increased mean latency from `135.40 ms/q` (BM25) and `125.03 ms/q` (Hybrid RRF) to `3,567.93 ms/q`, while delivering only `+0.0119` mean page Recall@5 over BM25 (`0.7976` vs. `0.7857`) and reducing `Page R@1`, `Page MRR`, `Page nDCG@5`, and `Doc R@5`. Two plausible factors observed in [`app/retrieval.py`](../../app/retrieval.py) and [`app/knowledge.py`](../../app/knowledge.py) are: (a) the general-domain MS MARCO MiniLM cross-encoder is not domain-adapted to Indian statutory phrasing, and (b) reranking is constrained to a `12`-chunk RRF pool (`pool_k = min(count, max(top_k * 2, 12))`), so pages absent from that initial pool cannot be recovered by the reranker.

5. **Small sample size limits statistical certainty:**
   The held-out test set contains **28 answerable queries** total, with per-category counts ranging from **2** (`multi_passage`) to **6** (`tk_tkdl_prior_art`), and only **4** queries in `patentability_exclusions`. Consequently, category-level error rates (such as `3/4` failures in `patentability_exclusions`) should be treated as **diagnostic evidence identifying concrete failure modes**, not as definitive population-level estimates.

---

## 5. Proposed Future Experiments (Proposed — Not Implemented)

The following improvements are **proposed diagnostic experiments only** and have **not** been implemented in the codebase or evaluated on the benchmark:

1. **Section- and heading-aware metadata:**
   Extract statutory section numbers, chapter headings, and rule identifiers during PDF ingestion (`scripts/acquire_and_ingest_corpus.py`) and prepend structured headers (e.g., `[The Patents Act, 1970 | Section 3(p) | Page 10]`) to chunk text and metadata so lexical and dense scorers can distinguish primary statutory definitions from secondary commentary.
2. **Page-aware reranking and expanded candidate pooling:**
   Test enlarging `pool_k` prior to reranking (or performing two-stage document/page aggregation before final top-5 chunk selection) and including document/page/section context in reranker inputs so exact statutory pages (such as Patents Act p. 10, p. 13, p. 35) are not truncated before reranking or misranked behind commentary pages.
3. **Regression tests for `OQ39`, `OQ40`, `OQ41`, `OQ44`, and `OQ47`:**
   Add targeted diagnostic regression checks tracking `(doc_id, page)` localization for `OQ39`, `OQ40`, `OQ41`, `OQ44`, and `OQ47` alongside the existing pipeline test suite.
4. **Validation-only tuning while preserving the held-out test set:**
   Perform all hyperparameter and architecture tuning (chunking boundaries, RRF fusion parameters, `pool_k`, and reranker selection/latency trade-offs) strictly on the `dev` (14) and `val` (24) splits while keeping the 40-query `test` split frozen until a single final verification run.
