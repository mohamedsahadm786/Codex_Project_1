"""PDF parsing utilities."""

from __future__ import annotations

import fitz


def extract_text_from_pdf(file_path: str) -> list[dict[str, int | str]]:
    """Extract non-empty text from each PDF page and return page-wise results.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        A list of dictionaries, each containing:
        - page_number: 1-based page index.
        - text: Extracted text from the page.

    Raises:
        ValueError: If the PDF file cannot be opened.
    """
    try:
        document = fitz.open(file_path)
    except Exception as exc:
        raise ValueError(f"Could not open PDF file '{file_path}': {exc}") from exc

    extracted_pages: list[dict[str, int | str]] = []
    with document:
        for page_index, page in enumerate(document, start=1):
            page_text = page.get_text("text").strip()
            if not page_text:
                continue
            extracted_pages.append({"page_number": page_index, "text": page_text})

    return extracted_pages
