# IP-SAKTI Sahayak — Corpus Provenance & Verified Official Sources

## 1. Verified Official Primary Corpus (`docs/corpus_manifest.json`)

The RAG evaluation and verified knowledge base use **9 primary statutory and regulatory PDFs** acquired directly from official Government of India / statutory authority portals (`.gov.in` / `.nic.in`), separated cleanly into:

- **Original PDFs:** `data/official_pdfs/` *(gitignored; reproducible via `backend/scripts/acquire_and_ingest_corpus.py`)*
- **Extracted Page Text:** `data/extracted_text/<doc_id>.jsonl` *(gitignored; preserves exact original PDF page numbers)*
- **Indexed Chunks:** `data/chroma/` *(gitignored; deterministic `doc_id` and `{doc_id}_p{page}_c{chunk}` IDs)*
- **Provenance Metadata:** [`docs/corpus_manifest.json`](corpus_manifest.json) *(committed)*

| Doc ID | Title | Issuing Authority | Edition / Amendments | Pages (Indexed) |
|---|---|---|---|---:|
| `doc_d57084888c69d70b` | *The Patents Act, 1970* | CGPDTM / IP India | Consolidated till `01-08-2024` | 69 (1–69) |
| `doc_51af3749e334fea6` | *The Patents (2nd Amendment) Rules, 2024 (G.S.R. 215(E))* | DPIIT / IP India | Gazetted `2024-03-16` | 9 (6–9 English) |
| `doc_2bab3cef1b08c071` | *Guidelines for Examination of Ayush Related Inventions, 2025* | CGPDTM / IP India | 2025 Edition | 20 (1–20) |
| `doc_6e4945840b00a79f` | *Guidelines for Processing of Patent Applications Relating to Traditional Knowledge and Biological Material, 2012* | CGPDTM / IP India | 2012 Edition *(note BD Act 2023 updates)* | 10 (2–10) |
| `doc_07aa58f3262a4d76` | *The Trade Marks Act, 1999 (Act No. 47 of 1999)* | Parliament / IP India | Enactment 1999 *(read with 2010/2021/2023 amendments)* | 51 (3–51) |
| `doc_9c5c10609b24eee3` | *The Trade Marks (Amendment) Act, 2010 (Act No. 40 of 2010)* | Parliament / IP India | Enacted `2010-09-21` | 7 (1–7) |
| `doc_ed72d976e3a338a9` | *The Biological Diversity Act, 2002 (As amended by 2023 Act) + BD Rules 2024/2025 + ABS Regulations, 2025* | National Biodiversity Authority (NBA) | Consolidated through `2025-05-06` | 150 (1–150) |
| `doc_d87ebe95ae9917e8` | *Model Procedures for Section 7 Prior Intimation by SBBs* | National Biodiversity Authority (NBA) | NBA Model Guidelines | 19 (1–19) |
| `doc_62bc0d8fd5f9d0c6` | *The Drugs and Cosmetics Act, 1940 & Rules, 1945* (ASU Chapter IVA, Rules Part XVI–XIX, Schedule T/TA GMP) | CDSCO / MoHFW | 2016 consolidated edition *(verify post-2016 AYUSH GSRs)* | 635 (pp. 26–33, 177–195, 553–574) |

> [!IMPORTANT]
> **Restricted TKDL Database Notice:** The proprietary Traditional Knowledge Digital Library (TKDL) formulation database itself is access-controlled by CSIR / Ministry of AYUSH for authorized patent offices. IP-SAKTI Sahayak does **not** claim to index restricted TKDL formulation records; it indexes only publicly published IP India / NBA / CDSCO legal & examination documents describing TKDL's prior-art role.

---

## 2. Starter Bundle Transparency (Non-Authoritative Practice Data)

The six short entries in `DEMO_KNOWLEDGE` (`backend/app/knowledge.py`) are **practice-example strings** retained strictly for zero-download unit tests and out-of-the-box UI demonstration (`is_demo: true`). They are **not** official law and are clearly marked as `SAMPLE DATA` in both the UI and API responses.

---

## 3. Reproducing Official Corpus Acquisition & Ingestion

From `projects/IP-SAKTI-Sahayak/backend`:

```bash
python scripts/acquire_and_ingest_corpus.py
```

This verifies SHA-256 checksums against `docs/corpus_manifest.json`, extracts page-level text to `data/extracted_text/`, and indexes deterministic chunks into `data/chroma/`.
