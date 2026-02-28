# Document Q&A RAG Pipeline

A FastAPI backend for asking natural-language questions over uploaded PDF documents using Retrieval-Augmented Generation (RAG).

The app:
- extracts text from PDFs,
- chunks text into retrievable pieces,
- embeds chunks into vectors,
- stores/searches vectors with FAISS,
- sends grounded context to Gemini,
- returns an answer with citations.

## Quick Start (2 Minutes)
1. Create and activate a virtual environment.
2. Install dependencies:
```powershell
pip install -r requirements.txt
```
3. Add your Gemini key in `.env`:
```env
GEMINI_API_KEY=your_api_key_here
```
4. Start the API:
```powershell
uvicorn main:app --reload
```
5. Open Swagger UI and test:
`http://127.0.0.1:8000/docs`

## Features
- `POST /upload` for PDF ingestion
- `POST /query` for grounded Q&A
- Persistent FAISS index on disk (`faiss_index/`)
- Reusable embedding model (`all-MiniLM-L6-v2`) for both ingestion and query
- LLM prompt constrained to provided context with citation instructions

## Project Structure
- `main.py` - FastAPI app with exactly two endpoints (`/upload`, `/query`)
- `models.py` - Pydantic request/response schemas
- `parser.py` - PDF text extraction (PyMuPDF / `fitz`)
- `chunker.py` - Text chunking (`chunk_size=500`, `chunk_overlap=50`)
- `embedder.py` - Shared sentence-transformers model + embedding helpers
- `vector_store.py` - FAISS add/search/save/load + metadata persistence
- `llm.py` - Prompt builder + Gemini API call
- `uploads/` - Saved uploaded PDFs
- `faiss_index/` - Saved vector index + metadata
- `test_*.py` - Manual pipeline/module test scripts

## Requirements
Install dependencies from `requirements.txt`.

Typical libraries used:
- `fastapi`
- `uvicorn`
- `pymupdf`
- `langchain`
- `langchain-community`
- `langchain-text-splitters`
- `sentence-transformers`
- `faiss-cpu`
- `google-genai`
- `python-dotenv`
- `pydantic`

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Add your Gemini API key to `.env`:

```env
GEMINI_API_KEY=your_api_key_here
```

## Run the API
```powershell
uvicorn main:app --reload
```

Then open:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

## API Usage
### 1) Upload PDFs
`POST /upload` (`multipart/form-data`)

Example:
```powershell
curl -X POST "http://127.0.0.1:8000/upload" `
  -H "accept: application/json" `
  -H "Content-Type: multipart/form-data" `
  -F "files=@uploads/your_doc.pdf"
```

Success response:
```json
{
  "message": "Files uploaded and processed successfully.",
  "files_processed": 1
}
```

### 2) Ask a Question
`POST /query` (`application/json`)

Request body:
```json
{
  "question": "What are the main obligations mentioned in the document?"
}
```

Example:
```powershell
curl -X POST "http://127.0.0.1:8000/query" `
  -H "accept: application/json" `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What are the main obligations mentioned in the document?\"}"
```

Success response:
```json
{
  "answer": "....",
  "citations": [
    "my_file.pdf (page 2)",
    "my_file.pdf (page 5)"
  ]
}
```

## Pipeline Overview
### Ingestion flow
1. Upload PDF file(s)
2. Save file(s) to `uploads/`
3. Extract page text (`parser.py`)
4. Split into chunks (`chunker.py`)
5. Create chunk embeddings (`embedder.py`)
6. Add vectors + metadata to FAISS (`vector_store.py`)
7. Persist index and metadata (`faiss_index/`)

### Query flow
1. Receive user question
2. Embed question (`embedder.py`)
3. Search nearest chunks (`vector_store.py`)
4. Build constrained prompt (`llm.py`)
5. Call Gemini (`llm.py`)
6. Return answer + citations

## Error Handling Notes
- Corrupted or unreadable PDFs are skipped during upload.
- PDFs with no extractable text are skipped.
- If no valid PDFs are processed, `/upload` returns a clear `400` error.
- If index is not available yet, `/query` returns a clear `400` error.
- Gemini API failures are raised with clear runtime errors from `llm.py`.

## Manual Test Scripts
- `python test_parser.py`
- `python test_chunker.py`
- `python test_embedder.py`
- `python test_vector_store.py`
- `python test_llm.py`

You can also pass explicit PDF paths to parser/chunker tests:
- `python test_parser.py uploads/your_file.pdf`
- `python test_chunker.py uploads/your_file.pdf`

## Important Conventions
- Keep `main.py` thin (coordination only).
- Keep business logic in module files (`parser.py`, `chunker.py`, etc.).
- Never hardcode API keys.
- Always use the same embedding model for ingestion and query.
- Keep chunk metadata with `source_filename` and `page_number`.
