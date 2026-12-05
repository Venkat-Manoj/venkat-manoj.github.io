from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import chromadb
import pytest

from app.knowledge import make_doc_id
from evaluation.metrics import verify_split_integrity
from scripts.acquire_and_ingest_corpus import (
    download_and_verify_pdf,
    expand_page_ranges,
    extract_document_pages,
    ingest_extracted_document,
    load_manifest,
)
from tests.test_rag_pipeline import _deterministic_embed, _make_pdf_bytes

PROJECT_DIR = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_DIR / "docs" / "corpus_manifest.json"
OFFICIAL_DATASET_PATH = PROJECT_DIR / "backend" / "evaluation" / "dataset_official.json"


def test_corpus_manifest_metadata_and_provenance():
    manifest = load_manifest(MANIFEST_PATH)
    docs = manifest["official_documents"]
    assert len(docs) == 9
    seen_ids = set()
    for doc in docs:
        sha = doc["sha256"]
        assert len(sha) == 64
        assert doc["doc_id"] == make_doc_id(sha)
        assert doc["doc_id"] not in seen_ids
        seen_ids.add(doc["doc_id"])
        url = doc["official_url"].lower()
        assert ".gov.in" in url or ".nic.in" in url
        assert int(doc["pdf_page_count"]) >= 1
        assert doc["amendment_version_info"]


def test_expand_page_ranges_handles_none_and_subsets():
    assert expand_page_ranges(5, None) == [1, 2, 3, 4, 5]
    assert expand_page_ranges(20, [[3, 5], [10, 12], [4, 6]]) == [3, 4, 5, 6, 10, 11, 12]


def test_official_dataset_splits_have_zero_leakage():
    payload = json.loads(OFFICIAL_DATASET_PATH.read_text(encoding="utf-8"))
    items = payload["items"]
    assert len(items) >= 60
    splits = {item["split"] for item in items}
    assert splits == {"dev", "val", "test"}

    integrity = verify_split_integrity(items)
    assert integrity["leak_free"] is True

    manifest_ids = {d["doc_id"] for d in load_manifest(MANIFEST_PATH)["official_documents"]}
    for item in items:
        if item["should_answer"]:
            assert item["expected_doc_ids"]
            assert all(did in manifest_ids for did in item["expected_doc_ids"])
            assert item["gold_anchors"]
        else:
            assert item["unanswerable_type"] in {"out_of_scope", "insufficient_evidence"}


def test_sha256_mismatch_and_page_count_guard(tmp_path):
    pdf_bytes = _make_pdf_bytes("Patents Act Section 3(p) Traditional Knowledge", pages=4)
    good_sha = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "sample.pdf").write_bytes(pdf_bytes)

    bad_entry = {
        "doc_id": make_doc_id(good_sha),
        "short_id": "sample_doc",
        "title": "Sample Statute",
        "local_filename": "sample.pdf",
        "official_url": "https://ipindia.gov.in/sample.pdf",
        "issuing_authority": "IP India",
        "jurisdiction": "India",
        "amendment_version_info": "v1",
        "sha256": "0" * 64,
        "pdf_page_count": 4,
    }
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_and_verify_pdf(bad_entry, pdf_dir=pdf_dir)

    good_entry = {**bad_entry, "sha256": good_sha, "pdf_page_count": 99}
    verified = download_and_verify_pdf(good_entry, pdf_dir=pdf_dir)
    assert verified.exists()
    with pytest.raises(ValueError, match="Page count mismatch"):
        extract_document_pages(good_entry, verified, extracted_dir=tmp_path / "ext")


def test_extract_page_ranges_preserves_original_pages_and_reindexes_cleanly(tmp_path, monkeypatch):
    monkeypatch.setattr("app.knowledge._embed", _deterministic_embed)
    pdf_bytes = _make_pdf_bytes("Ayurveda patent formulation prior art TKDL", pages=5)
    sha = hashlib.sha256(pdf_bytes).hexdigest()
    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir()
    pdf_path = pdf_dir / "subset.pdf"
    pdf_path.write_bytes(pdf_bytes)

    entry = {
        "doc_id": make_doc_id(sha),
        "short_id": "subset_doc",
        "title": "Subset Official Rules",
        "local_filename": "subset.pdf",
        "official_url": "https://ipindia.gov.in/subset.pdf",
        "issuing_authority": "IP India",
        "jurisdiction": "India",
        "amendment_version_info": "2024",
        "sha256": sha,
        "pdf_page_count": 5,
        "indexed_page_ranges": [[2, 4]],
    }
    jsonl_path = extract_document_pages(entry, pdf_path, extracted_dir=tmp_path / "extracted")
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["page"] for r in rows] == [2, 3, 4]

    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    col = client.get_or_create_collection("official_subset_test", metadata={"hnsw:space": "cosine"})
    inserted = ingest_extracted_document(entry, jsonl_path, chunk_size=1100, overlap=160, collection=col)
    assert inserted == 3
    got = col.get(include=["metadatas"])
    assert sorted(m["page"] for m in got["metadatas"]) == [2, 3, 4]
    assert all(m["source_type"] == "official-government-pdf" and m["is_demo"] is False for m in got["metadatas"])
    assert sorted(got["ids"]) == [
        f"{entry['doc_id']}_p2_c1",
        f"{entry['doc_id']}_p3_c1",
        f"{entry['doc_id']}_p4_c1",
    ]
