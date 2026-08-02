"""
Reranking stage.

Hybrid retrieval (vector + keyword, fused via RRF) is optimized for *recall*
across a fairly large candidate pool (RETRIEVAL_TOP_K, default 25) -- it's
cheap to compute a rank for many candidates. Reranking is optimized for
*precision*: a cross-encoder jointly encodes (query, chunk) pairs, which is
far more accurate than comparing two independently-computed embeddings, but
too slow to run over the whole corpus. This two-stage "retrieve wide, rerank
narrow" pattern is the standard production RAG architecture.

The cross-encoder model is loaded lazily (first request pays the cost) and
cached process-wide. If model loading fails for any reason (e.g. no internet
access to Hugging Face Hub in an air-gapped deployment), we log a warning and
fall back to passing the fused hybrid ranking straight through -- the system
stays fully functional, just without the precision boost.
"""
from app.config import get_settings
from app.logging_conf import get_logger
from app.retrieval.hybrid_retriever import RetrievedChunk

logger = get_logger("reranker")
settings = get_settings()

_model = None
_load_attempted = False


def _get_model():
    global _model, _load_attempted
    if _model is not None or _load_attempted:
        return _model
    _load_attempted = True
    try:
        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(settings.RERANKER_MODEL)
        logger.info("reranker_model_loaded", model=settings.RERANKER_MODEL)
    except Exception as exc:  # pragma: no cover - depends on network/model availability
        logger.warning("reranker_model_load_failed", error=str(exc))
        _model = None
    return _model


def rerank(query: str, candidates: list[RetrievedChunk], top_k: int | None = None) -> list[RetrievedChunk]:
    top_k = top_k or settings.RERANK_TOP_K

    if not settings.RERANKER_ENABLED or not candidates:
        return candidates[:top_k]

    model = _get_model()
    if model is None:
        # Fallback: hybrid fused order is already a reasonable approximation.
        return candidates[:top_k]

    pairs = [(query, c.content) for c in candidates]
    scores = model.predict(pairs)

    reranked = [c for _, c in sorted(zip(scores, candidates, strict=True), key=lambda x: x[0], reverse=True)]
    return reranked[:top_k]
