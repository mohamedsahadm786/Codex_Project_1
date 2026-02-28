"""FAISS vector index utilities for chunk storage and retrieval."""

from __future__ import annotations

import pickle
from pathlib import Path

import faiss
import numpy as np

INDEX_DIR = Path("faiss_index")
INDEX_FILE = INDEX_DIR / "index.faiss"
METADATA_FILE = INDEX_DIR / "metadata.pkl"

_index: faiss.IndexFlatL2 | None = None
_metadata: list[dict[str, int | str]] = []


def add_to_index(embeddings: np.ndarray, chunks: list[dict[str, int | str]]) -> None:
    """Add embeddings and matching chunk metadata to the FAISS index.

    Args:
        embeddings: 2D numpy array of shape (num_chunks, embedding_dim).
        chunks: Chunk metadata dictionaries aligned to embeddings by row index.

    Raises:
        ValueError: If embeddings/chunks are mismatched or embeddings are invalid.
    """
    global _index, _metadata

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D numpy array.")
    if embeddings.shape[0] != len(chunks):
        raise ValueError("Embeddings count must match number of chunks.")
    if embeddings.shape[0] == 0:
        return

    embeddings = embeddings.astype(np.float32, copy=False)
    embedding_dim = embeddings.shape[1]

    if _index is None:
        _index = faiss.IndexFlatL2(embedding_dim)
    elif _index.d != embedding_dim:
        raise ValueError("Embedding dimension does not match existing FAISS index dimension.")

    _index.add(embeddings)
    _metadata.extend(chunks)


def search_index(query_embedding: np.ndarray, top_k: int = 5) -> list[dict[str, int | str]]:
    """Search the FAISS index and return metadata for the most similar chunks.

    Args:
        query_embedding: 1D query embedding vector or 2D array with one row.
        top_k: Maximum number of nearest chunks to return.

    Returns:
        A list of chunk metadata dictionaries for the nearest results.
    """
    if _index is None or _index.ntotal == 0 or top_k <= 0:
        return []

    query = np.asarray(query_embedding, dtype=np.float32)
    if query.ndim == 1:
        query = query.reshape(1, -1)
    if query.ndim != 2 or query.shape[0] != 1:
        raise ValueError("Query embedding must be a 1D vector or a 2D array with one row.")
    if query.shape[1] != _index.d:
        raise ValueError("Query embedding dimension does not match FAISS index dimension.")

    k = min(top_k, _index.ntotal)
    _, indices = _index.search(query, k)

    results: list[dict[str, int | str]] = []
    for idx in indices[0]:
        if idx < 0:
            continue
        results.append(_metadata[idx])

    return results


def save_index() -> None:
    """Persist the FAISS index and metadata list to disk."""
    if _index is None:
        return

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(_index, str(INDEX_FILE))
    with METADATA_FILE.open("wb") as metadata_file:
        pickle.dump(_metadata, metadata_file)


def load_index() -> bool:
    """Load the FAISS index and metadata list from disk if available.

    Returns:
        True if both saved index and metadata were loaded, otherwise False.
    """
    global _index, _metadata

    if not INDEX_FILE.exists() or not METADATA_FILE.exists():
        _index = None
        _metadata = []
        return False

    _index = faiss.read_index(str(INDEX_FILE))
    with METADATA_FILE.open("rb") as metadata_file:
        _metadata = pickle.load(metadata_file)

    return True
