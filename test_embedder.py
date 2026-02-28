"""Simple manual test for embedding functions."""

from embedder import embed_chunks, embed_query


def run_test() -> None:
    """Run basic shape checks for chunk and query embeddings."""
    sample_chunks = [
        {
            "text": "FastAPI is a modern Python web framework for building APIs.",
            "source_filename": "doc1.pdf",
            "page_number": 1,
        },
        {
            "text": "RAG combines retrieval from documents with LLM generation.",
            "source_filename": "doc1.pdf",
            "page_number": 2,
        },
        {
            "text": "FAISS is commonly used for fast vector similarity search.",
            "source_filename": "doc2.pdf",
            "page_number": 1,
        },
    ]
    sample_question = "How does retrieval-augmented generation work?"

    chunk_embeddings = embed_chunks(sample_chunks)
    query_embedding = embed_query(sample_question)

    print(f"embed_chunks output shape: {chunk_embeddings.shape}")
    print(f"embed_query output shape: {query_embedding.shape}")


if __name__ == "__main__":
    run_test()
