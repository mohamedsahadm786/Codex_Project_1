"""Simple manual test for PDF text extraction."""

from pathlib import Path
import sys

from parser import extract_text_from_pdf


def run_test(sample_pdf_path: str | None = None) -> None:
    """Run a basic extraction test and print a short summary."""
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

        extracted_pages = extract_text_from_pdf(str(pdf_path))
        print(f"Pages extracted: {len(extracted_pages)}")

        if extracted_pages:
            first_page_text = str(extracted_pages[0]["text"])
            print(f"First page preview (200 chars): {first_page_text[:200]}")
        else:
            print("No extractable text was found in the PDF.")
    except FileNotFoundError as exc:
        print(f"File error: {exc}")
    except ValueError as exc:
        print(f"PDF open/extraction error: {exc}")


if __name__ == "__main__":
    path_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_test(path_arg)
