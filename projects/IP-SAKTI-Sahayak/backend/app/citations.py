"""Programmatic citation verification for IP-SAKTI Sahayak responses."""
from __future__ import annotations

import re
from typing import Any

EVIDENCE_ID_RE = re.compile(r"\[?(E\d+)\]?")
BRACKETED_EVIDENCE_RE = re.compile(r"\[(E\d+(?:\s*,\s*E\d+)*)\]")
PAGE_MENTION_RE = re.compile(r"\b(?:page|p\.)\s*(\d+)\b", re.IGNORECASE)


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


def extract_cited_ids(answer: str) -> list[str]:
    """Extract evidence IDs cited inside bracketed markers such as [E1] or [E1, E2]."""
    cited: list[str] = []
    seen: set[str] = set()
    for group in BRACKETED_EVIDENCE_RE.findall(answer or ""):
        for token in re.findall(r"E\d+", group):
            if token not in seen:
                seen.add(token)
                cited.append(token)
    return cited


def verify_citations(
    answer: str,
    evidence_map: dict[str, dict[str, Any]],
    *,
    require_citation: bool = True,
) -> dict[str, Any]:
    """Validate every evidence ID, source mention, and page mention against retrieved results.

    Returns a dictionary containing:
      - valid (bool)
      - cited_ids (list[str])
      - invalid_ids (list[str])
      - invalid_pages (list[int])
      - invalid_sources (list[str])
      - verified_citations (list[dict]) — built strictly from retrieved evidence_map
      - reason (str | None)
    """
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
        }

    if not evidence_map:
        return {
            "valid": False,
            "cited_ids": [],
            "invalid_ids": [],
            "invalid_pages": [],
            "invalid_sources": [],
            "verified_citations": [],
            "reason": "no_evidence_available",
        }

    cited_ids = extract_cited_ids(text)
    invalid_ids = [eid for eid in cited_ids if eid not in evidence_map]
    valid_ids = [eid for eid in cited_ids if eid in evidence_map]

    if invalid_ids:
        return {
            "valid": False,
            "cited_ids": valid_ids,
            "invalid_ids": invalid_ids,
            "invalid_pages": [],
            "invalid_sources": [],
            "verified_citations": [],
            "reason": f"invented_evidence_ids:{','.join(invalid_ids)}",
        }

    if require_citation and not valid_ids:
        return {
            "valid": False,
            "cited_ids": [],
            "invalid_ids": [],
            "invalid_pages": [],
            "invalid_sources": [],
            "verified_citations": [],
            "reason": "missing_evidence_citations",
        }

    cited_items = [evidence_map[eid] for eid in valid_ids] if valid_ids else list(evidence_map.values())
    allowed_pages = {int(item["page"]) for item in cited_items if item.get("page") is not None}
    all_retrieved_pages = {int(item["page"]) for item in evidence_map.values() if item.get("page") is not None}

    mentioned_pages = [int(p) for p in PAGE_MENTION_RE.findall(text)]
    invalid_pages = [p for p in mentioned_pages if p not in (allowed_pages or all_retrieved_pages)]
    if invalid_pages:
        return {
            "valid": False,
            "cited_ids": valid_ids,
            "invalid_ids": [],
            "invalid_pages": invalid_pages,
            "invalid_sources": [],
            "verified_citations": [],
            "reason": f"unverified_page_numbers:{','.join(map(str, invalid_pages))}",
        }

    # Verify any explicit "Practice Guide" / ".pdf" document names mentioned in prose exist in retrieved results.
    allowed_sources = {str(item.get("source", "")).lower() for item in cited_items}
    mentioned_pdfs = set(re.findall(r"\b[\w\-]+\.pdf\b", text, flags=re.IGNORECASE))
    mentioned_guides = set(re.findall(r"\b[A-Z][A-Za-z\s]+(?:Practice Guide|Practice Document)\b", text))
    invalid_sources = [
        name for name in (*mentioned_pdfs, *mentioned_guides)
        if name.strip().lower() not in allowed_sources
    ]
    if invalid_sources:
        return {
            "valid": False,
            "cited_ids": valid_ids,
            "invalid_ids": [],
            "invalid_pages": [],
            "invalid_sources": invalid_sources,
            "verified_citations": [],
            "reason": f"unverified_source_names:{','.join(invalid_sources)}",
        }

    return {
        "valid": True,
        "cited_ids": valid_ids,
        "invalid_ids": [],
        "invalid_pages": [],
        "invalid_sources": [],
        "verified_citations": cited_items,
        "reason": None,
    }
