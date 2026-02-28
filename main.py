"""FastAPI entrypoint exposing upload and query endpoints for the RAG pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException

from chunker import chunk_documents
from embedder import embed_chunks, embed_query
from llm import get_answer
from models import QueryRequest, QueryResponse, UploadResponse
from parser import extract_text_from_pdf
from vector_store import add_to_index, load_index, save_index, search_index

app = FastAPI(
    title="Document Q&A RAG Pipeline",
    swagger_ui_parameters={"syntaxHighlight": False},
)

UPLOADS_DIR = Path("uploads")
_index_available = False


@app.on_event("startup")
def startup_load_index() -> None:
    """Load persisted FAISS index and metadata at application startup."""
    global _index_available
    _index_available = load_index()


@app.post("/upload", response_model=UploadResponse)
async def upload_files(files: list[UploadFile] = File(...)):
    """Upload PDF files, ingest their content, and persist vector index updates."""
    global _index_available

    if not files:
        raise HTTPException(status_code=400, detail="No files were provided.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    processed_count = 0

    for upload in files:
        filename = Path(upload.filename or "").name
        if not filename:
            continue

        file_path = UPLOADS_DIR / filename
        try:
            with file_path.open("wb") as output_file:
                shutil.copyfileobj(upload.file, output_file)

            pages = extract_text_from_pdf(str(file_path))
            if not pages:
                continue

            chunks = chunk_documents(pages=pages, source_filename=filename)
            if not chunks:
                continue

            embeddings = embed_chunks(chunks)
            add_to_index(embeddings=embeddings, chunks=chunks)
            processed_count += 1
        except ValueError:
            # Corrupted or unreadable PDF; skip this file.
            continue
        finally:
            upload.file.close()

    if processed_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No valid PDF files were processed. Files may be corrupted or contain no extractable text.",
        )

    save_index()
    _index_available = True
    return UploadResponse(message="Files uploaded and processed successfully.", files_processed=processed_count)


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest) -> QueryResponse:
    """Answer a question by retrieving relevant chunks and calling the LLM module."""
    if not _index_available:
        raise HTTPException(
            status_code=400,
            detail="No FAISS index found yet. Upload PDF files first before querying.",
        )

    query_embedding = embed_query(request.question)
    retrieved_chunks = search_index(query_embedding=query_embedding, top_k=5)
    answer_payload = get_answer(question=request.question, retrieved_chunks=retrieved_chunks)

    return QueryResponse(
        answer=str(answer_payload["answer"]),
        citations=[str(citation) for citation in answer_payload["citations"]],
    )
