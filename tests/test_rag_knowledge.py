from src.rag_knowledge import load_and_chunk_documents, KnowledgeRetriever, answer_question


def test_load_and_chunk_documents_returns_nonempty_chunks():
    chunks = load_and_chunk_documents()
    assert len(chunks) > 0
    for c in chunks:
        assert c["doc"] and c["title"] and c["text"]


def test_retriever_finds_relevant_chunk_for_kpi_question():
    retriever = KnowledgeRetriever()
    results = retriever.retrieve("What does TRx mean and how is it defined?", top_k=2)
    assert len(results) > 0
    assert any("TRx" in r["text"] for r in results)


def test_retriever_finds_relevant_chunk_for_reallocation_question():
    retriever = KnowledgeRetriever()
    results = retriever.retrieve("What is the budget reallocation approval threshold?", top_k=2)
    assert len(results) > 0
    assert any("15%" in r["text"] for r in results)


def test_answer_question_fallback_mode_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = answer_question("What is channel ROI?")
    assert result["mode"] == "fallback"
    assert len(result["sources"]) > 0
    assert "ROI" in result["answer"] or "roi" in result["answer"].lower()


def test_answer_question_handles_irrelevant_query_gracefully(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = answer_question("What is the capital of France?")
    # should not crash; either finds nothing relevant or returns low-similarity chunks
    assert "answer" in result
