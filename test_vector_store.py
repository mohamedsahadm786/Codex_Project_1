"""Simple manual test for FAISS add/save/load/search flow."""

from embedder import embed_chunks, embed_query
from vector_store import add_to_index, load_index, save_index, search_index


def run_test() -> None:
    """Validate vector store persistence and retrieval with fake chunks."""
    fake_chunks = [
        {
            "text": "FastAPI is a high-performance web framework for building APIs with Python.",
            "source_filename": "guide_a.pdf",
            "page_number": 1,
        },
        {
            "text": "RAG retrieves relevant document chunks before asking an LLM to generate answers.",
            "source_filename": "guide_a.pdf",
            "page_number": 2,
        },
        {
            "text": "FAISS supports efficient nearest-neighbor search over dense vector embeddings.",
            "source_filename": "guide_b.pdf",
            "page_number": 1,
        },
        {
            "text": "Chunk overlap helps preserve context continuity between adjacent text segments.",
            "source_filename": "guide_b.pdf",
            "page_number": 2,
        },
        {
            "text": "Sentence Transformers can embed both passages and queries in the same vector space.",
            "source_filename": "guide_c.pdf",
            "page_number": 1,
        },
    ]

    embeddings = embed_chunks(fake_chunks)
    add_to_index(embeddings, fake_chunks)
    save_index()

    loaded = load_index()
    print(f"Index loaded from disk: {loaded}")

    query = "How does FAISS search similar document chunks?"
    query_embedding = embed_query(query)
    results = search_index(query_embedding, top_k=3)

    print(f"Top {len(results)} search results:")
    for rank, chunk in enumerate(results, start=1):
        print(f"\nResult {rank}:")
        print(f"source_filename: {chunk['source_filename']}")
        print(f"page_number: {chunk['page_number']}")
        print(f"text: {chunk['text']}")


if __name__ == "__main__":
    run_test()
