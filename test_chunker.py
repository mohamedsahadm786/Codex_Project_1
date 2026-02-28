"""Simple manual test for parser + chunker flow."""

from pathlib import Path
import sys

from chunker import chunk_documents
from parser import extract_text_from_pdf


def run_test(sample_pdf_path: str | None = None) -> None:
    """Run parser and chunker on a sample PDF and print chunk summaries."""
    try:
        if sample_pdf_path:
            pdf_path = Path(sample_pdf_path)
        else:
            uploads_dir = Path("uploads")
            pdf_files = sorted(uploads_dir.glob("*.pdf"))
            if not pdf_files:
                raise FileNotFoundError("No PDF files found in uploads/")
            pdf_path = pdf_files[0]

        if not pdf_path.exists():
            raise FileNotFoundError(f"Sample PDF not found at: {pdf_path}")

        pages = extract_text_from_pdf(str(pdf_path))
        chunks = chunk_documents(pages=pages, source_filename=pdf_path.name)

        print(f"Total number of chunks produced: {len(chunks)}")
        print("First 3 chunks:")
        for idx, chunk in enumerate(chunks[:3], start=1):
            print(f"\nChunk {idx}:")
            print(f"Text: {chunk['text']}")
            print(f"Metadata: source_filename={chunk['source_filename']}, page_number={chunk['page_number']}")
    except FileNotFoundError as exc:
        print(f"File error: {exc}")
    except ValueError as exc:
        print(f"PDF parse error: {exc}")
    except Exception as exc:
        print(f"Unexpected error: {exc}")


if __name__ == "__main__":
    path_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_test(path_arg)
