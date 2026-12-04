from fastapi.testclient import TestClient

from app.knowledge import chunk_text
from app.main import app


def test_chunk_text_empty_input():
    assert chunk_text("   \n ") == []


def test_chunk_text_covers_text_with_overlap():
    text = "A " * 1800
    chunks = chunk_text(text, chunk_size=400, overlap=60)
    assert len(chunks) > 3
    assert all(chunks)
    assert "A" in "".join(chunks)


def test_invalid_chunk_parameters_are_rejected():
    try:
        chunk_text("some text", chunk_size=10, overlap=10)
    except ValueError:
        return
    raise AssertionError("Expected invalid chunk settings to raise ValueError")


def test_agent_uses_retrieval_only_when_groq_is_not_configured(monkeypatch):
    from app.agent import run_ip_sakti_agent
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    evidence = [{"text": "Practice passage", "source": "Practice Guide", "page": 1, "is_demo": True}]
    result = run_ip_sakti_agent("What does the passage say?", lambda query, n_results: evidence)
    assert result["mode"] == "retrieval-only"
    assert "Practice Guide" in result["answer"]
    assert "PRACTICE DATA" in result["answer"]


def test_api_health_sources_chat_and_frontend(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(
        "app.main.list_sources",
        lambda: [{"source": "Ayurveda IP Practice Guide", "source_type": "practice-example", "is_demo": True, "chunks": 1}],
    )
    monkeypatch.setattr(
        "app.main.search_knowledge",
        lambda query, n_results=4: [{
            "text": "Sample practice passage on IP categories.",
            "source": "Ayurveda IP Practice Guide",
            "page": 1,
            "source_type": "practice-example",
            "is_demo": True,
            "distance": 0.15,
        }],
    )
    client = TestClient(app)

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["vector_store"] == "ChromaDB"

    home = client.get("/")
    assert home.status_code == 200
    assert "IP-SAKTI Sahayak" in home.text

    sources = client.get("/api/sources")
    assert sources.status_code == 200
    assert sources.json()["sources"][0]["is_demo"] is True

    chat = client.post("/api/chat", json={"message": "What IP categories exist?"})
    assert chat.status_code == 200
    body = chat.json()
    assert body["mode"] == "retrieval-only"
    assert body["citations"][0]["page"] == 1


def test_upload_rejects_non_pdf_and_invalid_header():
    client = TestClient(app)
    res_txt = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert res_txt.status_code == 415

    res_empty = client.post(
        "/api/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert res_empty.status_code == 400

    res_fake = client.post(
        "/api/documents/upload",
        files={"file": ("fake.pdf", b"not a pdf", "application/pdf")},
    )
    assert res_fake.status_code == 415
