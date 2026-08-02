import uuid

from app.retrieval import reranker
from app.retrieval.hybrid_retriever import RetrievedChunk


def _make_chunk(content: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        content=content,
        page_number=1,
        section_title=None,
        filename="doc.pdf",
        doc_type="pdf",
        vector_rank=1,
        keyword_rank=None,
        fused_score=score,
    )


def test_rerank_falls_back_to_fused_order_when_model_unavailable(monkeypatch):
    """If the cross-encoder can't be loaded (e.g. no network in an air-gapped
    deployment), the system must stay fully functional rather than erroring
    out on every chat request."""
    monkeypatch.setattr(reranker, "_get_model", lambda: None)

    chunks = [_make_chunk("a", 0.9), _make_chunk("b", 0.5), _make_chunk("c", 0.1)]
    result = reranker.rerank("some query", chunks, top_k=2)

    assert len(result) == 2
    assert result[0].content == "a"
    assert result[1].content == "b"


def test_rerank_reorders_by_cross_encoder_score(monkeypatch):
    class FakeModel:
        def predict(self, pairs):
            # Deliberately invert the fused order to prove the cross-encoder
            # score -- not the incoming order -- determines the final ranking.
            return [i for i in range(len(pairs))]

    monkeypatch.setattr(reranker, "_get_model", lambda: FakeModel())

    chunks = [_make_chunk("low_relevance", 0.9), _make_chunk("high_relevance", 0.1)]
    result = reranker.rerank("query", chunks, top_k=2)

    assert result[0].content == "high_relevance"
    assert result[1].content == "low_relevance"


def test_rerank_disabled_returns_top_k_of_input_order(monkeypatch):
    monkeypatch.setattr(reranker.settings, "RERANKER_ENABLED", False)
    chunks = [_make_chunk("a", 0.9), _make_chunk("b", 0.5)]

    result = reranker.rerank("query", chunks, top_k=1)

    assert len(result) == 1
    assert result[0].content == "a"
    monkeypatch.setattr(reranker.settings, "RERANKER_ENABLED", True)


def test_rerank_empty_candidates_returns_empty():
    assert reranker.rerank("query", [], top_k=5) == []
