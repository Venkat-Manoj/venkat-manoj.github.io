"""Programmatic claim-level citation integrity and lexical grounding helpers."""
from __future__ import annotations

import json
import re
from typing import Any

BRACKETED_EVIDENCE_RE = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
PAGE_MENTION_RE = re.compile(r"\b(?:page|p\.)\s*(\d+)\b", re.IGNORECASE)
PDF_MENTION_RE = re.compile(r"\b[\w\-]+\.pdf\b", re.IGNORECASE)
PRACTICE_TITLE_RE = re.compile(r"\b[A-Z][A-Za-z\s]+(?:Practice Guide|Practice Document)\b")
STATUTE_TITLE_RE = re.compile(
    r"\b(?:The\s+)?(?:"
    r"Patents\s+(?:\(2nd\s+Amendment\)\s+)?(?:Act|Rules)(?:,\s*\d{4})?|"
    r"Trade\s+Marks\s+(?:\(Amendment\)\s+)?(?:Act|Rules)(?:,\s*\d{4})?|"
    r"Biological\s+Diversity\s+(?:\(Amendment\)\s+)?(?:Act|Rules|Regulations)(?:,\s*\d{4})?|"
    r"Drugs\s+and\s+Cosmetics\s+(?:Act|Rules)(?:,\s*\d{4})?|"
    r"Guidelines\s+for\s+(?:Examination\s+of\s+)?Ayush\s+Related\s+Inventions(?:,\s*\d{4})?|"
    r"Guidelines\s+for\s+Processing\s+of\s+Patent\s+Applications\s+Relating\s+to\s+Traditional\s+Knowledge[^\.,;\[]*|"
    r"(?:Copyright|Designs|Geographical\s+Indications)\s+Act(?:,\s*\d{4})?|"
    r"ABS\s+Regulations(?:,\s*\d{4})?"
    r")\b",
    re.IGNORECASE,
)
DISCLAIMER_RE = re.compile(
    r"educational\s+(?:research\s+)?tool|not\s+(?:formal\s+)?legal\s+advice|verify\s+current\s+requirements",
    re.IGNORECASE,
)
WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")


def assign_evidence_ids(results: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Attach stable evidence IDs (E1, E2, ...) to retrieved chunks."""
    tagged: list[dict[str, Any]] = []
    evidence_map: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(results, start=1):
        eid = f"E{index}"
        enriched = {**item, "evidence_id": eid}
        tagged.append(enriched)
        evidence_map[eid] = enriched
    return tagged, evidence_map


def extract_cited_ids(text: str) -> list[str]:
    """Extract evidence IDs cited inside bracketed markers such as [E1] or [E1, E2]."""
    cited: list[str] = []
    seen: set[str] = set()
    for group in BRACKETED_EVIDENCE_RE.findall(text or ""):
        for token in re.findall(r"E\d+", group):
            if token not in seen:
                seen.add(token)
                cited.append(token)
    return cited


def _lexical_grounding_ratio(claim_text: str, supporting_texts: list[str]) -> float:
    """Compute heuristic content-word overlap ratio (proxy only, not entailment)."""
    stop = {
        "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
        "may", "can", "not", "into", "when", "such", "than", "also", "other", "should",
        "about", "which", "your", "have", "has", "been", "only", "used", "using",
        "under", "section", "rule", "act", "rules", "guidelines", "page", "pages",
    }
    tokens = [
        t for t in WORD_TOKEN_RE.findall((claim_text or "").lower())
        if len(t) > 2 and t not in stop and not re.fullmatch(r"e\d+", t)
    ]
    if not tokens:
        return 0.0
    ev_tokens = set(WORD_TOKEN_RE.findall(" ".join(supporting_texts).lower()))
    return round(sum(1 for t in tokens if t in ev_tokens) / len(tokens), 4)


def _source_matches(mentioned: str, item: dict[str, Any]) -> bool:
    """Check whether an explicitly named source/statute/PDF matches the cited evidence item."""
    item_source = str(item.get("source", ""))
    m = re.sub(r"[^a-z0-9\s]", " ", (mentioned or "").lower()).split()
    s = re.sub(r"[^a-z0-9\s]", " ", item_source.lower()).split()
    if not m or not s:
        return False
    m_str = " ".join(m)
    s_str = " ".join(s)
    if m_str == s_str or m_str in s_str:
        return True
    # Match core statute/guideline identity tokens (ignoring generic words like the/act/rules/of/and/year).
    generic = {"the", "of", "and", "for", "act", "rules", "guidelines", "guideline", "amendment", "regulations"}
    m_core = [tok for tok in m if tok not in generic and not tok.isdigit()]
    s_core = set(tok for tok in s if tok not in generic and not tok.isdigit())
    if m_core and all(tok in s_core for tok in m_core):
        return True
    # Allow verbatim statutory cross-references quoted inside official government PDFs (never for .pdf or demo/uploads).
    if (
        not item.get("is_demo")
        and item.get("source_type") == "official-government-pdf"
        and not (mentioned or "").lower().endswith(".pdf")
    ):
        text_norm = " ".join(re.sub(r"[^a-z0-9\s]", " ", str(item.get("text", "")).lower()).split())
        if m_str in text_norm:
            return True
    return False


def _extract_source_mentions(text: str) -> list[str]:
    mentions: list[str] = []
    seen: set[str] = set()
    for pattern in (PDF_MENTION_RE, PRACTICE_TITLE_RE, STATUTE_TITLE_RE):
        for match in pattern.findall(text or ""):
            cleaned = re.sub(r"\s+", " ", match).strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                mentions.append(cleaned)
    return mentions


def _split_prose_into_claims(answer: str) -> list[str]:
    """Split prose/bullets into claim units while keeping statutory citations intact."""
    chunks: list[str] = []
    for raw_line in (answer or "").splitlines():
        line = raw_line.strip()
        if not line or DISCLAIMER_RE.search(line):
            continue
        parts = re.split(r"(?<!\bp)(?<!\bs)(?<!\bsec)(?<!\bno)(?<!\brs)\.\s+(?=[A-Z•\[])", line)
        for part in parts:
            cleaned = part.strip(" .-•*\t")
            if not cleaned or DISCLAIMER_RE.search(cleaned):
                continue
            chunks.append(cleaned)
    return chunks


def parse_structured_answer(raw_text: str) -> dict[str, Any] | None:
    """Parse strict JSON structured claim output from the LLM, if present."""
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1).strip() if fenced else text
    if not (candidate.startswith("{") and candidate.endswith("}")):
        return None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    if "claims" not in parsed and "insufficient_evidence" not in parsed:
        return None

    claims_in = parsed.get("claims") or []
    if not isinstance(claims_in, list):
        return None
    normalized_claims: list[dict[str, Any]] = []
    for entry in claims_in:
        if not isinstance(entry, dict):
            continue
        claim_txt = str(entry.get("claim") or entry.get("text") or "").strip()
        raw_eids = entry.get("evidence_ids") or []
        if isinstance(raw_eids, str):
            raw_eids = [raw_eids]
        eids: list[str] = []
        for raw_eid in raw_eids:
            for tok in re.findall(r"E\d+", str(raw_eid).upper()):
                if tok not in eids:
                    eids.append(tok)
        # Also collect any inline [E#] embedded inside claim text itself.
        for tok in extract_cited_ids(claim_txt):
            if tok not in eids:
                eids.append(tok)
        if claim_txt:
            normalized_claims.append({
                "claim": claim_txt,
                "evidence_ids": eids,
                "qualifier": str(entry.get("qualifier") or "").strip() or None,
            })

    return {
        "insufficient_evidence": bool(parsed.get("insufficient_evidence", False)),
        "summary": str(parsed.get("summary") or "").strip(),
        "claims": normalized_claims,
    }


def format_structured_answer(structured: dict[str, Any]) -> str:
    """Render verified structured claims into readable cited response text."""
    lines: list[str] = []
    summary = structured.get("summary") or ""
    if summary:
        lines.append(summary)
    for item in structured.get("claims") or []:
        tags = ", ".join(item["evidence_ids"])
        qual = f" ({item['qualifier']})" if item.get("qualifier") else ""
        lines.append(f"• {item['claim']}{qual} [{tags}]")
    lines.append("This is an educational research tool, not legal advice. Verify current requirements against official sources.")
    return "\n".join(lines)


def verify_structured_claims(
    claims: list[dict[str, Any]],
    evidence_map: dict[str, dict[str, Any]],
    *,
    require_citation: bool = True,
) -> dict[str, Any]:
    """Verify strict claim-by-claim pairing between evidence IDs and cited source/page metadata."""
    if not evidence_map:
        return {
            "valid": False,
            "cited_ids": [],
            "invalid_ids": [],
            "invalid_pages": [],
            "invalid_sources": [],
            "uncited_claims": [],
            "verified_citations": [],
            "reason": "no_evidence_available",
            "citation_integrity": {"valid": False, "strict_claim_pairing": True, "reason": "no_evidence_available"},
            "claim_support_summary": {
                "total_claims": len(claims),
                "claims_with_valid_citations": 0,
                "mean_lexical_grounding_overlap": 0.0,
                "note": "Lexical grounding is a surface overlap proxy, not semantic entailment.",
                "per_claim": [],
            },
        }

    all_cited_ids: list[str] = []
    seen_ids: set[str] = set()
    invalid_ids: list[str] = []
    invalid_pages: list[int] = []
    invalid_sources: list[str] = []
    uncited_claims: list[str] = []
    per_claim_support: list[dict[str, Any]] = []
    valid_claim_count = 0

    for entry in claims:
        claim_text = str(entry.get("claim") or "").strip()
        claim_eids = list(entry.get("evidence_ids") or [])
        for eid in claim_eids:
            if eid not in seen_ids:
                seen_ids.add(eid)
                all_cited_ids.append(eid)

        missing_eids = [eid for eid in claim_eids if eid not in evidence_map]
        invalid_ids.extend(eid for eid in missing_eids if eid not in invalid_ids)

        if require_citation and not claim_eids:
            uncited_claims.append(claim_text[:120])

        paired_items = [evidence_map[eid] for eid in claim_eids if eid in evidence_map]
        allowed_pages = {int(it["page"]) for it in paired_items if it.get("page") is not None}

        claim_bad_pages = [
            int(p) for p in PAGE_MENTION_RE.findall(claim_text)
            if not paired_items or int(p) not in allowed_pages
        ]
        invalid_pages.extend(p for p in claim_bad_pages if p not in invalid_pages)

        claim_bad_sources = [
            name for name in _extract_source_mentions(claim_text)
            if not paired_items or not any(_source_matches(name, it) for it in paired_items)
        ]
        invalid_sources.extend(s for s in claim_bad_sources if s not in invalid_sources)

        claim_integrity_ok = (
            not missing_eids
            and not claim_bad_pages
            and not claim_bad_sources
            and (bool(claim_eids) or not require_citation)
        )
        if claim_integrity_ok and paired_items:
            valid_claim_count += 1

        overlap = _lexical_grounding_ratio(
            claim_text, [str(it.get("text", "")) for it in paired_items]
        )
        per_claim_support.append({
            "claim": claim_text,
            "evidence_ids": claim_eids,
            "integrity_ok": claim_integrity_ok,
            "paired_sources": [
                {"evidence_id": it["evidence_id"], "source": it.get("source"), "page": it.get("page")}
                for it in paired_items
            ],
            "lexical_grounding_overlap": overlap,
        })

    valid_ids = [eid for eid in all_cited_ids if eid in evidence_map]
    verified_items = [evidence_map[eid] for eid in valid_ids]
    reason: str | None = None
    if invalid_ids:
        reason = f"invented_evidence_ids:{','.join(invalid_ids)}"
    elif require_citation and not claims:
        reason = "missing_claims"
    elif require_citation and uncited_claims:
        reason = "missing_evidence_citations"
    elif invalid_pages:
        reason = f"unverified_page_numbers:{','.join(map(str, invalid_pages))}"
    elif invalid_sources:
        reason = f"unverified_source_names:{','.join(invalid_sources)}"

    valid = reason is None
    mean_overlap = (
        round(sum(c["lexical_grounding_overlap"] for c in per_claim_support) / len(per_claim_support), 4)
        if per_claim_support
        else 0.0
    )
    return {
        "valid": valid,
        "cited_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "invalid_pages": invalid_pages,
        "invalid_sources": invalid_sources,
        "uncited_claims": uncited_claims,
        "verified_citations": verified_items if valid else [],
        "reason": reason,
        "citation_integrity": {
            "valid": valid,
            "strict_claim_pairing": True,
            "valid_ids": valid_ids,
            "invalid_ids": invalid_ids,
            "invalid_pages": invalid_pages,
            "invalid_sources": invalid_sources,
            "uncited_claims_count": len(uncited_claims),
            "reason": reason,
        },
        "claim_support_summary": {
            "total_claims": len(per_claim_support),
            "claims_with_valid_citations": valid_claim_count,
            "mean_lexical_grounding_overlap": mean_overlap,
            "note": "Lexical grounding is a deterministic surface overlap heuristic, not semantic entailment.",
            "per_claim": per_claim_support,
        },
    }


def verify_citations(
    answer: str,
    evidence_map: dict[str, dict[str, Any]],
    *,
    require_citation: bool = True,
) -> dict[str, Any]:
    """Validate every evidence ID, source mention, and page mention on each claim segment."""
    text = (answer or "").strip()
    if not text:
        return {
            "valid": False,
            "cited_ids": [],
            "invalid_ids": [],
            "invalid_pages": [],
            "invalid_sources": [],
            "verified_citations": [],
            "reason": "empty_answer",
            "citation_integrity": {"valid": False, "strict_claim_pairing": True, "reason": "empty_answer"},
            "claim_support_summary": {"total_claims": 0, "claims_with_valid_citations": 0, "mean_lexical_grounding_overlap": 0.0, "per_claim": []},
        }

    structured = parse_structured_answer(text)
    if structured is not None:
        return verify_structured_claims(
            structured["claims"],
            evidence_map,
            require_citation=require_citation and not structured["insufficient_evidence"],
        )

    # Prose path: split into claim units and enforce claim-by-claim ID <-> (source, page) pairing.
    segments = _split_prose_into_claims(text)
    if not segments:
        segments = [text]
    prose_claims: list[dict[str, Any]] = []
    for seg in segments:
        seg_ids = extract_cited_ids(seg)
        prose_claims.append({"claim": seg, "evidence_ids": seg_ids})
    return verify_structured_claims(prose_claims, evidence_map, require_citation=require_citation)
