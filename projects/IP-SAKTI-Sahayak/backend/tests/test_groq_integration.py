"""Optional live Groq integration tests. Skipped in CI unless RUN_LIVE_GROQ_TESTS=1."""
from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env", override=True)

RUN_LIVE = os.getenv("RUN_LIVE_GROQ_TESTS", "").strip() == "1" and bool(os.getenv("GROQ_API_KEY", "").strip())


@pytest.mark.skipif(not RUN_LIVE, reason="Optional live Groq test; set RUN_LIVE_GROQ_TESTS=1 and GROQ_API_KEY to run.")
def test_live_groq_rag_tool_calling():
    from app.agent import run_ip_sakti_agent
    from app.knowledge import search_knowledge

    res = run_ip_sakti_agent("What role can traditional knowledge documentation play in patent prior-art research?", search_knowledge)
    assert res["mode"] == "groq-rag-tool-calling"
    assert "search_knowledge" in res["tool_calls"]
    assert res["citation_verification"]["valid"] is True
    assert res["citations"]
