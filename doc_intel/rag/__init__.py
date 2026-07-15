"""Qdrant vector store — index document chunks and search across them."""
from __future__ import annotations
import hashlib
from doc_intel.config import (
    QDRANT_HOST, QDRANT_PORT, QDRANT_API_KEY,
    QDRANT_COLLECTION, EMBED_DIM,
)


def _qdrant_client():
    from qdrant_client import QdrantClient
    if QDRANT_API_KEY:
        return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY)
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def _embed(texts: list[str]) -> list[list[float]]:
    """Embed texts using a simple hash-based mock (no external API needed).

    In production replace with:
      - anthropic.Anthropic().embeddings.create(...)  when available
      - openai.embeddings.create(model="text-embedding-3-small", input=texts)
      - sentence-transformers locally

    Hash mock enables full pipeline testing without an embedding API key.
    """
    import struct, math
    result = []
    for text in texts:
        h = hashlib.sha256(text.encode()).digest()
        floats = []
        for i in range(0, min(len(h), EMBED_DIM * 4), 4):
            chunk = h[i:i+4] if i+4 <= len(h) else h[i:] + b'\x00'*(4-(len(h)-i))
            val = struct.unpack('>f', chunk)[0]
            floats.append(0.0 if math.isnan(val) or math.isinf(val) else val)
        # pad to EMBED_DIM
        while len(floats) < EMBED_DIM:
            floats.append(0.0)
        result.append(floats[:EMBED_DIM])
    return result


def ensure_collection() -> None:
    from qdrant_client.models import Distance, VectorParams
    client = _qdrant_client()
    existing = [c.name for c in client.get_collections().collections]
    if QDRANT_COLLECTION not in existing:
        client.create_collection(
            collection_name=QDRANT_COLLECTION,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )


def index_document(
    doc_id: str,
    filename: str,
    doc_type: str,
    chunks: list[str],
) -> int:
    """Embed and store document chunks in Qdrant. Returns number of points stored."""
    from qdrant_client.models import PointStruct
    if not chunks:
        return 0

    ensure_collection()
    client = _qdrant_client()
    vectors = _embed(chunks)

    points = []
    for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
        point_id = int(hashlib.md5(f"{doc_id}:{i}".encode()).hexdigest()[:8], 16)
        points.append(PointStruct(
            id=point_id,
            vector=vector,
            payload={
                "doc_id": doc_id,
                "chunk_index": i,
                "doc_type": doc_type,
                "filename": filename,
                "text": chunk,
            },
        ))

    client.upsert(collection_name=QDRANT_COLLECTION, points=points)
    return len(points)


def search(query: str, top_k: int = 5, doc_type: str | None = None) -> list[dict]:
    """Semantic search across indexed documents. Returns list of chunk payloads."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue
    ensure_collection()
    client = _qdrant_client()
    query_vector = _embed([query])[0]

    search_filter = None
    if doc_type:
        search_filter = Filter(
            must=[FieldCondition(key="doc_type", match=MatchValue(value=doc_type))]
        )

    hits = client.search(
        collection_name=QDRANT_COLLECTION,
        query_vector=query_vector,
        limit=top_k,
        with_payload=True,
        query_filter=search_filter,
    )
    return [{"score": h.score, **h.payload} for h in hits]
