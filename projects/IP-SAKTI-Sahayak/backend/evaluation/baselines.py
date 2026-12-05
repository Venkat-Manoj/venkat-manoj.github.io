"""Retrieval and chunking configurations compared in IP-SAKTI Sahayak evaluation."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalConfig:
    name: str
    mode: str  # dense | bm25 | hybrid
    chunk_size: int
    overlap: int
    use_reranker: bool = False
    top_k: int = 5


BASELINE_CONFIGS: list[EvalConfig] = [
    EvalConfig(
        name="Baseline A — Dense (MiniLM-L6-v2, 1100/160)",
        mode="dense",
        chunk_size=1100,
        overlap=160,
        use_reranker=False,
    ),
    EvalConfig(
        name="Baseline B — BM25 Lexical (1100/160)",
        mode="bm25",
        chunk_size=1100,
        overlap=160,
        use_reranker=False,
    ),
    EvalConfig(
        name="Improved C — Hybrid RRF (Dense + BM25, 1100/160)",
        mode="hybrid",
        chunk_size=1100,
        overlap=160,
        use_reranker=False,
    ),
    EvalConfig(
        name="Chunk Variant D — Hybrid RRF (220/40)",
        mode="hybrid",
        chunk_size=220,
        overlap=40,
        use_reranker=False,
    ),
    EvalConfig(
        name="Optional E — Hybrid RRF + CrossEncoder (1100/160)",
        mode="hybrid",
        chunk_size=1100,
        overlap=160,
        use_reranker=True,
    ),
]


OFFICIAL_BASELINE_CONFIGS: list[EvalConfig] = [
    EvalConfig(
        name="Baseline A — Dense (MiniLM-L6-v2, 1100/160)",
        mode="dense",
        chunk_size=1100,
        overlap=160,
        use_reranker=False,
    ),
    EvalConfig(
        name="Baseline B — BM25 Lexical (1100/160)",
        mode="bm25",
        chunk_size=1100,
        overlap=160,
        use_reranker=False,
    ),
    EvalConfig(
        name="Improved C — Hybrid RRF (Dense + BM25, 1100/160)",
        mode="hybrid",
        chunk_size=1100,
        overlap=160,
        use_reranker=False,
    ),
    EvalConfig(
        name="Chunk Variant D — Hybrid RRF (600/100)",
        mode="hybrid",
        chunk_size=600,
        overlap=100,
        use_reranker=False,
    ),
    EvalConfig(
        name="Reranked E — Hybrid RRF + CrossEncoder (1100/160)",
        mode="hybrid",
        chunk_size=1100,
        overlap=160,
        use_reranker=True,
    ),
]
