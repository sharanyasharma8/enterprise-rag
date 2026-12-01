import uuid

from qdrant_client import AsyncQdrantClient, models

from app.config import get_settings

settings = get_settings()

_client: AsyncQdrantClient | None = None


def get_qdrant_client() -> AsyncQdrantClient:
    global _client
    if _client is None:
        if settings.QDRANT_URL:
            _client = AsyncQdrantClient(
                url=settings.QDRANT_URL,
                api_key=settings.QDRANT_API_KEY,
                timeout=30,
            )
        else:
            _client = AsyncQdrantClient(
                host=settings.QDRANT_HOST,
                port=settings.QDRANT_PORT,
                timeout=30,
            )
    return _client


async def ensure_collection() -> None:
    """Ensure collection and metadata indexes, including indexes added by later upgrades."""
    client = get_qdrant_client()
    collections = await client.get_collections()
    names = {collection.name for collection in collections.collections}

    if settings.QDRANT_COLLECTION not in names:
        await client.create_collection(
            collection_name=settings.QDRANT_COLLECTION,
            vectors_config=models.VectorParams(
                size=settings.QDRANT_VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )

    collection_info = await client.get_collection(settings.QDRANT_COLLECTION)
    existing_indexes = set((collection_info.payload_schema or {}).keys())
    required_indexes = [
        ("document_id", models.PayloadSchemaType.KEYWORD),
        ("doc_type", models.PayloadSchemaType.KEYWORD),
        ("owner_id", models.PayloadSchemaType.KEYWORD),
        ("page_number", models.PayloadSchemaType.INTEGER),
        ("section_title", models.PayloadSchemaType.KEYWORD),
    ]
    for field, schema in required_indexes:
        if field not in existing_indexes:
            await client.create_payload_index(
                collection_name=settings.QDRANT_COLLECTION,
                field_name=field,
                field_schema=schema,
            )


async def upsert_chunks(points: list[dict]) -> None:
    client = get_qdrant_client()
    await client.upsert(
        collection_name=settings.QDRANT_COLLECTION,
        points=[
            models.PointStruct(id=str(point["id"]), vector=point["vector"], payload=point["payload"])
            for point in points
        ],
    )


def _build_filter(
    owner_id: uuid.UUID,
    document_ids: list[uuid.UUID] | None = None,
    doc_types: list[str] | None = None,
    page_number: int | None = None,
    section_title: str | None = None,
) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(key="owner_id", match=models.MatchValue(value=str(owner_id)))
    ]
    if document_ids:
        must.append(
            models.FieldCondition(
                key="document_id", match=models.MatchAny(any=[str(document_id) for document_id in document_ids])
            )
        )
    if doc_types:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchAny(any=doc_types)))
    if page_number is not None:
        must.append(models.FieldCondition(key="page_number", match=models.MatchValue(value=page_number)))
    if section_title is not None:
        must.append(models.FieldCondition(key="section_title", match=models.MatchValue(value=section_title)))
    return models.Filter(must=must)


async def vector_search(
    query_vector: list[float],
    owner_id: uuid.UUID,
    limit: int,
    document_ids: list[uuid.UUID] | None = None,
    doc_types: list[str] | None = None,
    page_number: int | None = None,
    section_title: str | None = None,
) -> list[models.ScoredPoint]:
    client = get_qdrant_client()
    query_filter = _build_filter(owner_id, document_ids, doc_types, page_number, section_title)
    result = await client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )
    return result.points


async def delete_document_vectors(document_id: uuid.UUID) -> None:
    client = get_qdrant_client()
    await client.delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=str(document_id)),
                    )
                ]
            )
        ),
    )


async def close_qdrant_client() -> None:
    """Close the process-wide Qdrant HTTP connection pool on shutdown."""
    global _client
    if _client is not None:
        await _client.close()
        _client = None
