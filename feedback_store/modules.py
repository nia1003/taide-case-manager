"""Feedback store for TAIDE Case Manager.

Rated Q&A turns (query, retrieved chunks, response, reward_score) are chunked,
embedded with mistral-embed and upserted into Qdrant. Retrieval only returns
points whose reward_score is above a threshold, so well-rated answers can be
reused as extra context.
"""
import json
from datetime import datetime
from typing import Any, Dict, List

from mistralai import Mistral
from qdrant_client import QdrantClient, models
from qdrant_client.models import FieldCondition, Filter, Range

def chunk(text: str, method: str = "char", size: int = 20) -> List[str]:
    if method == "char":
        return [text[i:i+size] for i in range(0, len(text), size)]
    else:
        raise ValueError(f"Unsupported method: {method}")

def json_chunks_with_metadata(
    json_path: str,
    method: str = "char",
    size: int = 20,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        for obj in data:
            chunks = obj.get("retrieved_chunks", [])
            chunk_ids = obj.get("chunk_ids", [])
            reward = obj.get("reward_score")
            for i, chunk_text in enumerate(chunks):
                for c in chunk(chunk_text, method=method, size=size):
                    items.append({
                        "text": c,
                        "reward_score": reward,
                        "query": obj.get("query"),
                        "response": obj.get("response"),
                        "prompt_used": obj.get("prompt_used"),
                        "chunk_ids": chunk_ids
                    })
    return items


def get_or_create_collection(
    api_key: str,
    url: str,
    collection_name: str,
    dimension: int,
    metric: str = "cosine",
    indexed_fields: Dict[str, str] = None,  
) -> QdrantClient:

    # No URL configured: run against an in-memory Qdrant so the demo works locally.
    client = QdrantClient(url=url, api_key=api_key) if url else QdrantClient(":memory:")

    # 1) Create collection if missing
    existing = [col.name for col in client.get_collections().collections]
    if collection_name not in existing:
        print(f"Creating collection '{collection_name}' …")
        vectors_config = models.VectorParams(
            size=dimension,
            distance={
                "cosine": models.Distance.COSINE,
                "euclid": models.Distance.EUCLID,
                "dot": models.Distance.DOT,
            }[metric],
        )
        client.create_collection(
            collection_name=collection_name,
            vectors_config=vectors_config,
        )
        print("Collection is being initialized")
    else:
        print(f"Collection '{collection_name}' already exists.")

    # 2) Ensure payload indexes for any numeric metadata fields
    if indexed_fields:
        for field_name, field_type in indexed_fields.items():
            print(f"Ensuring payload index on '{field_name}' ({field_type}) …")
            client.create_payload_index(
              collection_name=collection_name,
              field_name=field_name,
              field_schema=field_type,
              wait=True
            )
        print("All specified payload indexes are ensured.")

    return client


def embed_text(inputs: List[str], api_key: str) -> List[List[float]]:

    model = "mistral-embed"
    client = Mistral(api_key=api_key)

    resp = client.embeddings.create(model=model, inputs=inputs)
    return [item.embedding for item in resp.data]


def upsert_text_embeddings(
    client: QdrantClient,
    collection_name: str,
    items: List[Dict[str, Any]],
    vectors: List[List[float]],
) -> Dict[str, Any]:

    assert len(items) == len(vectors), "must match"
    ts = datetime.utcnow().isoformat()
    points = []
    for i, (item, vec) in enumerate(zip(items, vectors), start=1):
        points.append(models.PointStruct(
            id=i,
            vector=vec,
            payload={
                "text": item.get("text", ""),
                "query": item.get("query", ""),
                "retrieved_chunks": item.get("retrieved_chunks", []),
                "chunk_ids": item.get("chunk_ids", []),
                "prompt_used": item.get("prompt_used", ""),
                "response": item.get("response", ""),
                "reward_score": item.get("reward_score", 0.0),
                "retriever_metadata": item.get("retriever_metadata", ""),
                "timestamp": ts,
            }
        ))
    client.upsert(collection_name=collection_name, wait=True, points=points)
    return {"status": "ok", "upserted": len(points)}


def search_similar_texts(
    client: QdrantClient,
    collection_name: str,
    query: str,
    embed_fn,
    top_k: int = 5,
    reward_score: int = 1,
    verbose: bool = True,
    api_key: str = None
) -> List[Dict]:
    query_vec = embed_fn([query], api_key=api_key)[0]

    payload_filter = Filter(
        must=[
            FieldCondition(
                key="reward_score",
                range=Range(gt=reward_score)
            )
        ]
    )
    results = client.search(
            collection_name=collection_name,
            query_vector=query_vec,
            limit=top_k,
            with_payload=True,
            query_filter=payload_filter
        )

    if verbose:
        print(f"\nSearch results for query: '{query}' (reward_score > {reward_score})")
        if not results:
            print("No results matching the reward_score filter.")
        for m in results:
            txt = m.payload.get("text", "").replace("\n", " ")[:80]
            rate = m.payload.get("reward_score")
            print(f"  id={m.id:<8} score={m.score:.3f} reward_score={rate}")
            print(f"    snippet: {txt}")

    return results
