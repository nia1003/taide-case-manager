from typing import List, Dict
from dotenv import load_dotenv

load_dotenv()

from modules import (
    chunk,
    json_chunks_with_metadata,
    get_or_create_collection,
    embed_text,
    upsert_text_embeddings,
    search_similar_texts,
)

import os
from pathlib import Path
from datetime import datetime

COLLECTION_NAME = "taide_feedback_demo"
JSON_FILE       = "data.json"
CHUNK_METHOD    = "char"
CHUNK_SIZE      = 20

QDRANT_URL   = os.getenv("QDRANT_URL")
QDRANT_KEY   = os.getenv("QDRANT_API_KEY")
MISTRAL_KEY  = os.getenv("MISTRAL_KEY")
print(f"Qdrant: {QDRANT_URL or 'in-memory'}")

print("Loading & chunking data …")
items = json_chunks_with_metadata(
    json_path=JSON_FILE,
    method=CHUNK_METHOD,
    size=CHUNK_SIZE,
)
texts = [item["text"] for item in items]
print(f"Total chunks to embed: {len(texts)}")

client = get_or_create_collection(
    api_key=QDRANT_KEY,
    url=QDRANT_URL,
    collection_name=COLLECTION_NAME,
    dimension=1024,
    metric="cosine",
    indexed_fields={"reward_score": "integer"},
)

print("Generating embeddings via Mistral API …")
vectors = embed_text(texts, api_key=MISTRAL_KEY)
print(f"Got {len(vectors)} embeddings.")

print("Upserting to Qdrant …")
resp = upsert_text_embeddings(
    client=client,
    collection_name=COLLECTION_NAME,
    items=items,
    vectors=vectors,
)
print(f"Upsert complete: {resp}")

print("\nRunning sample query …")
query = "高血壓病人平常需要注意什麼?"
matches = search_similar_texts(
    client=client,
    collection_name=COLLECTION_NAME,
    query=query,
    reward_score=1,
    embed_fn=embed_text,
    api_key=MISTRAL_KEY,
)

for m in matches:
    payload = m.payload
    print(
        f"- \"{payload.get('text')}\"\n"
        f"    score: {m.score:.3f}  "
        f"feedback_rate: {payload.get('reward_score')}  "
        f"query: {payload.get('query')}\n"
    )