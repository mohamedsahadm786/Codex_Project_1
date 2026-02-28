"""Embedding utilities shared by ingestion and query flows."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer


# Load once at import time and reuse everywhere in the app.
EMBEDDING_MODEL = SentenceTransformer("all-MiniLM-L6-v2")


def embed_chunks(chunks: list[dict[str, int | str]]) -> np.ndarray:
    """Generate embeddings for chunk text using the shared embedding model.

    Args:
        chunks: Chunk dictionaries containing at least a `text` field.

    Returns:
        A 2D numpy array with one embedding vector per chunk.
    """
    if not chunks:
        embedding_dim = EMBEDDING_MODEL.get_sentence_embedding_dimension()
        return np.empty((0, embedding_dim), dtype=np.float32)

    texts = [str(chunk["text"]) for chunk in chunks]
    return EMBEDDING_MODEL.encode(texts, convert_to_numpy=True)


def embed_query(query: str) -> np.ndarray:
    """Generate an embedding vector for a single query string.

    Args:
        query: User query text.

    Returns:
        A 1D numpy array representing the query embedding.
    """
    return EMBEDDING_MODEL.encode(query, convert_to_numpy=True)
