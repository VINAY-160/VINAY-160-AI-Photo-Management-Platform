"""
Thin wrapper around ChromaDB (persistent, local mode — no separate
server process needed, which keeps the Docker image simple). Stores
one vector per photo, keyed by photo_id, so natural-language search
is a single nearest-neighbour query.
"""
import chromadb
import numpy as np

from app.core.config import CHROMA_COLLECTION_NAME, CHROMA_PERSIST_DIR

_client = None
_collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        _collection = _client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def upsert_embedding(photo_id: int, embedding: np.ndarray, metadata: dict) -> None:
    collection = get_collection()
    collection.upsert(
        ids=[str(photo_id)],
        embeddings=[embedding.tolist()],
        metadatas=[metadata],
    )


def query_by_embedding(embedding: np.ndarray, top_k: int = 10) -> list[dict]:
    collection = get_collection()
    results = collection.query(query_embeddings=[embedding.tolist()], n_results=top_k)

    hits = []
    ids = results.get("ids", [[]])[0]
    distances = results.get("distances", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    for photo_id, distance, meta in zip(ids, distances, metadatas):
        hits.append({"photo_id": int(photo_id), "score": 1 - distance, "metadata": meta})
    return hits


def delete_embedding(photo_id: int) -> None:
    collection = get_collection()
    collection.delete(ids=[str(photo_id)])
