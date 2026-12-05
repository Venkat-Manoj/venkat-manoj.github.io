# IP-SAKTI Sahayak — Human Claim-Level Faithfulness Audit Report

- **Audit Date:** 2026-12-05
- **Model Audited:** `openai/gpt-oss-20b` (`official_answer_report.json` held-out test outputs)
- **Methodology:** Manual claim-by-claim verification of live Groq RAG outputs (24 structured claims + 8 distinct summary/abstention assertions = 32 factual propositions) inspected against verbatim extracted PDF pages in data/extracted_text/*.jsonl.

## Summary Counts (32 Manually Audited Claims)

| Label | Count | Share | Definition |
|---|---:|---:|---|
| `supported` | 20 | 62.5% | Claim and statutory qualifiers match the cited retrieved passage without material distortion. |
| `partially_supported` | 9 | 28.1% | Core proposition appears in the cited passage, but the claim omits a statutory condition/exception or contains minor section/subsection numbering drift across chunk boundaries. |
| `unsupported` | 3 | 9.4% | Claim materially misstates standing, role assignment, or lacks support in the specifically cited passage/page. |
| **Total Audited Claims** | **32** | **100.0%** | **Spans 15 test queries across all statutory domains + abstention checks** |

## Key Audit Findings (Why Manual Claim Review Matters Beyond Automated Metrics)

1. **Automated citation integrity (`[E#]` + source + page) passed on all 13 LLM answers above**, yet manual claim review uncovered **9 `partially_supported`** and **3 `unsupported`** propositions (`37.5%` combined nuance/error rate).
2. **Legal standing inversion (`CA02`, `CA03`):** Under Section 25 of the Patents Act, the model swapped opposition standing—writing that a *patent applicant* or *patent holder* files oppositions rather than a third-party/person interested.
3. **Cross-page section/subsection drift (`CA15`, `CA17`, `CA18`, `CA19`):** Because `1100`-character PDF chunks cut across page/section boundaries, the model got the substantive legal rule verbatim right while misattributing surrounding subsection numbers (e.g., citing `Section 26(3)` instead of `25(4)` on p.14, or `Section 29(1)/(2)` instead of `30(1)/(2)` on p.16).
4. **Cross-page office/section confusion (`CA10`):** Cited p.10 of TK Guidelines 2012 (Controllers/Examiners compliance) for TK screening instead of p.3 (`RECS Section`).

## Complete 32-Claim Audit Table

| ID | Query | Type | Cited Source & Page | Label | Reviewer Assessment |
|---|---|---|---|---|---|
| CA01 | OQ42 | summary | E1 · `doc_6e4945840b00a79f` p.3 | **partially_supported** | Page 3 of TK Guidelines 2012 supports pre- and post-grant opposition under clause (j) for non-disclosure/wrong origin of biological material, whereas oral/traditional knowledge anticipation is clause (k) of Sections 25(1)/(2) — the summary conflates clause (j) with both grounds. |
| CA02 | OQ42 | structured_claim | E1 · `doc_6e4945840b00a79f` p.3 | **unsupported** | Standing error: pre-grant opposition under Section 25(1) is filed by a third party/any person opposing the patent application, not by 'a patent applicant' against themselves. |
| CA03 | OQ42 | structured_claim | E1 · `doc_6e4945840b00a79f` p.3 | **unsupported** | Standing error: post-grant opposition under Section 25(2) is filed against the patentee by a 'person interested', not by the 'patent holder'. |
| CA04 | OQ48 | structured_claim | E1 · `doc_2bab3cef1b08c071` p.9 | **supported** | Matches AYUSH Examination Guidelines 2025 p.9 verbatim ('Ayurveda, Siddha, Unani and Sowa-Rigpa as well as Yoga'). |
| CA05 | OQ48 | summary | E1 · `doc_2bab3cef1b08c071` p.9 | **supported** | Directly stated on p.9 ('conducts prior art search to evaluate the novelty and inventive step using the Traditional Knowledge Digital Library (TKDL)'). |
| CA06 | OQ49 | structured_claim | E1 · `doc_2bab3cef1b08c071` p.11 | **partially_supported** | Core technical reasoning matches p.11 verbatim, though p.11 uses permissive phrasing ('Thus the process could be patentable') rather than an unconditional 'is patentable'. |
| CA07 | OQ49 | structured_claim | E1 · `doc_2bab3cef1b08c071` p.11 | **supported** | Matches Guiding Principle 2 and Illustration 1 on p.11 ('specific ratios leading to unexpected technical effect... establish non-obviousness'). |
| CA08 | OQ51 | structured_claim | E1 · `doc_2bab3cef1b08c071` p.14 | **supported** | Accurately summarizes Guiding Principle 5 Illustration 1 (Zingiber zerumbet / bitter ginger for asthma/inflammation) on p.14. |
| CA09 | OQ51 | summary | E1 · `doc_2bab3cef1b08c071` p.14 | **supported** | Matches Guiding Principle 5 on p.14 ('merely selecting one or more ingredient for the same said therapeutic activity cannot be considered as inventive'). |
| CA10 | OQ53 | structured_claim | E1 · `doc_6e4945840b00a79f` p.10 | **unsupported** | Cross-page mismatch: cited E1 (p.10) covers CGPDTM compliance on NBA commodity exemption, whereas actual screening classification is assigned to the RECS Section on p.3 (not retrieved in E1). |
| CA11 | OQ53 | structured_claim | E1 · `doc_6e4945840b00a79f` p.10 | **partially_supported** | Page 10 states 'approval of NBA should be sought for any biological resources derived from India and used in an invention for which patent application is filed', but the phrasing 'before filing' omits the statutory proviso on p.3 allowing permission before grant/sealing. |
| CA12 | OQ54 | structured_claim | E1 · `doc_6e4945840b00a79f` p.9 | **partially_supported** | Substantively aligns with p.9/p.3 (no patent shall be granted without NBA permission; objection under s.10(4)), though procedurally the Examiner raises an objection while the Controller refuses under s.15. |
| CA13 | OQ55 | structured_claim | E1 · `doc_07aa58f3262a4d76` p.8 | **supported** | Verbatim match with Trade Marks Act 1999 Section 11(2) on p.8 (note: the exact sub-clause is 11(2) without '(a)', while proposition is completely faithful). |
| CA14 | OQ55 | structured_claim | E1 · `doc_07aa58f3262a4d76` p.8 | **supported** | Verbatim match with Section 11(3)(a) on p.8 ('liable to be prevented --- (a) by virtue of any law in particular the law of passing off protecting an unregistered trade mark'). |
| CA15 | OQ56 | structured_claim | E3 · `doc_07aa58f3262a4d76` p.14 | **partially_supported** | The six-month to one-year restoration rule is verbatim on p.14, but the model mislabeled the parenthetical section as 'Section 26(3)' when it is actually Section 25(4) (Section 25 heading stood on p.13). |
| CA16 | OQ56 | summary | E3 · `doc_07aa58f3262a4d76` p.14 | **supported** | Summary omits the erroneous section label and states the exact timeline verbatim from p.14. |
| CA17 | OQ57 | structured_claim | E1 · `doc_07aa58f3262a4d76` p.16 | **partially_supported** | Spoken-use infringement is verbatim on p.16, but the qualifier misnumbered subsection (9) — Section 29(9) — as 'Section 29(1)'. |
| CA18 | OQ57 | structured_claim | E1 · `doc_07aa58f3262a4d76` p.16 | **partially_supported** | Substance matches p.16 ('in accordance with honest practices in industrial or commercial matters'), but the qualifier attributes it to Section 29(1)(a) instead of Section 30(1)(a). |
| CA19 | OQ57 | structured_claim | E1 · `doc_07aa58f3262a4d76` p.16 | **partially_supported** | Descriptive-characteristics exception matches p.16 verbatim, but the qualifier attributes it to Section 29(2)(a) instead of Section 30(2)(a). |
| CA20 | OQ58 | structured_claim | E2 · `doc_9c5c10609b24eee3` p.5 | **supported** | Matches Section 36F(1) on p.5 verbatim (noting only that subsequent designation records from its extension-recording date). |
| CA21 | OQ58 | structured_claim | E2 · `doc_9c5c10609b24eee3` p.5 | **supported** | Matches Section 36F(2) on p.5 verbatim. |
| CA22 | OQ59 | structured_claim | E1 · `doc_ed72d976e3a338a9` p.13 | **partially_supported** | Matches Section 6(1) on p.13 for persons under Section 3(2), though Section 6(1A) on the same page prescribes NBA *registration* rather than prior approval for Indian Section 7 entities. |
| CA23 | OQ59 | summary | E1 · `doc_ed72d976e3a338a9` p.13 | **supported** | Verified on p.13 ('including those deposited in repositories outside India, or traditional knowledge associated thereto'). |
| CA24 | OQ60 | structured_claim | E1 · `doc_ed72d976e3a338a9` p.14 | **supported** | Verbatim match with Section 7(1) proviso on p.14. |
| CA25 | OQ60 | structured_claim | E1 · `doc_ed72d976e3a338a9` p.14 | **supported** | Matches Section 7(1) proviso on p.14 (subject under Section 7(2) to a Biodiversity Management Committee certificate of origin). |
| CA26 | OQ60 | structured_claim | E1 · `doc_ed72d976e3a338a9` p.14 | **supported** | Verbatim match with Section 7(1) proviso on p.14. |
| CA27 | OQ60 | structured_claim | E1 · `doc_ed72d976e3a338a9` p.14 | **supported** | Verbatim match with Section 7(1) proviso on p.14 ('only who have been practising indigenous medicines, including Indian systems of medicine as profession for sustenance and livelihood'). |
| CA28 | OQ66 | structured_claim | E1 · `doc_62bc0d8fd5f9d0c6` p.179 | **supported** | Verbatim match with Rule 155B(2) on p.179 ('issued for a period of five years from the date of issuance of the license'). |
| CA29 | OQ66 | structured_claim | E5 · `doc_62bc0d8fd5f9d0c6` p.554 | **supported** | Matches Schedule T Part I 1.1 Factory Premises items (i)-(vi) on p.554 verbatim. |
| CA30 | OQ66 | summary | E1 · `doc_62bc0d8fd5f9d0c6` p.179 | **supported** | Supported across E1 (p.179) and E5 (p.554) in the multi-passage answer. |
| CA31 | OQ73 | abstention_assertion | Abstention (no source) | **supported** | Verified true across the entire 9-document corpus: First Schedule rupee fee tables are absent from the indexed statutory texts; system properly refused in insufficient-evidence mode. |
| CA32 | OQ74 | abstention_assertion | Abstention (no source) | **supported** | Verified true: only the primary Trade Marks Act 1999 and 2010 Amendment Act are indexed (not 2017 Rules fee schedules); system properly refused in insufficient-evidence mode. |
