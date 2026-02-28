"""Text chunking utilities for parsed PDF pages."""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    pages: list[dict[str, int | str]], source_filename: str
) -> list[dict[str, int | str]]:
    """Split parsed page text into overlapping chunks with source metadata.

    Args:
        pages: Parsed pages from `extract_text_from_pdf`, each containing
            `page_number` and `text`.
        source_filename: The name of the source PDF file.

    Returns:
        A list of chunk dictionaries. Each dictionary contains:
        - text: Chunk text.
        - source_filename: Source PDF filename.
        - page_number: 1-based page number where the chunk came from.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks: list[dict[str, int | str]] = []

    for page in pages:
        page_number = int(page["page_number"])
        page_text = str(page["text"])
        for chunk_text in splitter.split_text(page_text):
            chunks.append(
                {
                    "text": chunk_text,
                    "source_filename": source_filename,
                    "page_number": page_number,
                }
            )

    return chunks
