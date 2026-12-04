# IP-SAKTI Sahayak — Corpus Provenance & Verified Source Ingestion Guide

## 1. Starter Bundle Transparency (Sample Practice Data)

The six initial entries seeded into ChromaDB on first startup (`DEMO_KNOWLEDGE` in `backend/app/knowledge.py`) are **practice-example passages** carried over from the original project prototype:

| Doc ID | Source Label | Page | Classification |
|---|---|---:|---|
| `demo_ayurveda_ip` | `Ayurveda IP Practice Guide` | 1 | `practice-example` (`is_demo: true`) |
| `demo_patent_guidance` | `Patent Guidance Practice Document` | 2 | `practice-example` (`is_demo: true`) |
| `demo_traditional_knowledge` | `Traditional Knowledge Practice Guide` | 3 | `practice-example` (`is_demo: true`) |
| `demo_abs_guidance` | `ABS Practice Guide` | 4 | `practice-example` (`is_demo: true`) |
| `demo_trademark_guidance` | `Trademark Practice Guide` | 5 | `practice-example` (`is_demo: true`) |
| `demo_regulatory_guidance` | `Ayurveda Regulatory Practice Guide` | 6 | `practice-example` (`is_demo: true`) |

These six entries **are not official statutes, rules, notifications, or legal advice**. They exist solely to demonstrate retrieval, page citation, and evaluation mechanics out of the box.

---

## 2. Authoritative Indian IP & Regulatory Sources (Recommended Ingestion Targets)

Before using IP-SAKTI Sahayak for domain research, replace or augment the starter corpus by downloading official PDFs directly from authoritative issuing bodies and uploading them via `/api/documents/upload`:

| Authority | Domain Scope | Official Portal |
|---|---|---|
| **India Code** (Legislative Dept., Ministry of Law & Justice) | Consolidated Central Acts (e.g., *The Patents Act, 1970*, *The Trade Marks Act, 1999*, *The Biological Diversity Act, 2002*, *The Geographical Indications of Goods Act, 1999*, *The Drugs and Cosmetics Act, 1940*) | https://www.indiacode.nic.in/ |
| **CGPDTM / IP India** (Office of the Controller General of Patents, Designs & Trade Marks) | Patent Examination Guidelines (including Traditional Knowledge / Biotechnology), Trade Marks Manual, GI Registry | https://ipindia.gov.in/ |
| **Ministry of AYUSH** | Ayurveda drug licensing, ASU pharmacopoeia references, regulatory notifications, GMP guidelines | https://ayush.gov.in/ |
| **National Biodiversity Authority (NBA)** | Access and Benefit Sharing (ABS) guidelines, Biological Diversity Rules, ABS forms & notifications | http://nbaindia.org/ |
| **CSIR — TKDL** (Traditional Knowledge Digital Library) | Official documentation on TKDL prior-art database scope and defensive protection | https://www.tkdl.res.in/ |

---

## 3. Source Verification Checklist (Required Before Indexing)

Do **not** treat a cached, third-party blog, or older PDF as current law. Before indexing any official document, record and verify:

1. **Exact Document Title & Issuing Authority:** Confirm the PDF originates from the official `.gov.in` / `.nic.in` / `.res.in` domain.
2. **Official URL:** Store the canonical download URL in your provenance log.
3. **Publication & Effective Date / Amendments:** Check India Code or Gazette notifications for subsequent amendments (for example, *Biological Diversity (Amendment) Act, 2023* or updated *Patents (Amendment) Rules*).
4. **Jurisdiction:** Confirm applicability (e.g., Union of India central statute vs. State Biodiversity Board rules).
5. **Document Version & SHA-256 Fingerprint:** IP-SAKTI automatically computes the uploaded PDF's SHA-256 digest (`doc_hash`), assigns deterministic `doc_id = doc_<sha256[:16]>`, and prevents silent duplicate indexing.
6. **Retrieval Date & Page Provenance:** Preserve exact PDF page numbers (`page`) across chunks so every answer citation maps back to the original page.

---

## 4. Document Lifecycle Controls

- **Duplicate Prevention:** Uploading a PDF with a matching SHA-256 returns `status: "duplicate"` without creating duplicate chunks.
- **Explicit Re-index:** Pass `?reindex=true` to `/api/documents/upload` to replace an existing document's chunks cleanly.
- **Targeted Deletion:** `DELETE /api/sources/{doc_id}` deletes only the chunks belonging to `doc_id` without modifying any other indexed documents.
