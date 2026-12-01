from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.metrics import EMBEDDING_INPUT_TOKENS_TOTAL

settings = get_settings()
_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

_BATCH_SIZE = 100  # OpenAI embeddings endpoint accepts batched input; keeps ingestion fast + cheap
_embedding_tokens_used = 0


def get_embedding_tokens_used() -> int:
    """Return the provider-reported embedding token count for this process."""
    return _embedding_tokens_used


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
async def _embed_batch(texts: list[str]) -> list[list[float]]:
    response = await _client.embeddings.create(model=settings.OPENAI_EMBEDDING_MODEL, input=texts)
    if response.usage is not None:
        global _embedding_tokens_used
        _embedding_tokens_used += int(response.usage.prompt_tokens)
        EMBEDDING_INPUT_TOKENS_TOTAL.inc(response.usage.prompt_tokens)
    return [item.embedding for item in response.data]


async def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts, batching to respect API limits."""
    if not texts:
        return []
    vectors: list[list[float]] = []
    for i in range(0, len(texts), _BATCH_SIZE):
        batch = texts[i : i + _BATCH_SIZE]
        vectors.extend(await _embed_batch(batch))
    return vectors


async def embed_query(text: str) -> list[float]:
    vectors = await _embed_batch([text])
    return vectors[0]


async def close_embedding_client() -> None:
    """Close the process-wide OpenAI async client during worker shutdown."""
    await _client.close()
