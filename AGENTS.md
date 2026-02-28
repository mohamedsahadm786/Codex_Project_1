# Project: Document Q&A RAG Pipeline

## Purpose
A FastAPI backend that lets users upload PDF documents and query them
using natural language. The system uses RAG (Retrieval-Augmented
Generation): it finds relevant chunks from uploaded PDFs and passes
them to an LLM to generate grounded answers with citations.

## Two Core Flows
1. Ingestion Flow: PDF upload -> text extraction -> chunking -> embedding -> FAISS storage
2. Query Flow: user question -> query embedding -> FAISS search -> prompt building -> LLM -> answer + citations

## Implemented Files and Responsibilities
- `main.py` -> Thin FastAPI coordinator with exactly two endpoints (`/upload`, `/query`) and startup FAISS load.
- `models.py` -> Pydantic v2 schemas: `QueryRequest`, `QueryResponse`, `UploadResponse`.
- `parser.py` -> `extract_text_from_pdf(file_path)` using PyMuPDF (`fitz`), skipping empty pages and raising `ValueError` when file open fails.
- `chunker.py` -> `chunk_documents(pages, source_filename)` using `RecursiveCharacterTextSplitter` with `chunk_size=500`, `chunk_overlap=50`.
- `embedder.py` -> Module-level `SentenceTransformer("all-MiniLM-L6-v2")` reused by:
  - `embed_chunks(chunks)`
  - `embed_query(query)`
- `vector_store.py` -> FAISS Flat L2 store with metadata persistence:
  - `add_to_index(embeddings, chunks)`
  - `search_index(query_embedding, top_k=5)`
  - `save_index()`
  - `load_index()`
- `llm.py` -> Prompt + Gemini integration:
  - `build_prompt(question, retrieved_chunks)`
  - `get_answer(question, retrieved_chunks)`
  Uses `python-dotenv` and `google-genai` client (`from google import genai`) with model `gemini-2.5-flash`.
- `.env` -> Contains `GEMINI_API_KEY` (never hardcode keys).
- `uploads/` -> Uploaded PDF storage on disk.
- `faiss_index/` -> Persisted FAISS index and metadata.

## Test Files Added
- `test_parser.py` -> Runs parser on a PDF from `uploads/` (or a provided path), prints page count and first-page preview.
- `test_chunker.py` -> Runs parser + chunker, prints total chunks and first 3 chunk text/metadata.
- `test_embedder.py` -> Tests `embed_chunks` and `embed_query`, prints output array shapes.
- `test_vector_store.py` -> End-to-end vector store test: add, save, load, search, and print top 3 results.
- `test_llm.py` -> Calls `get_answer` with realistic trade-law chunks and prints answer + citations.

## API Endpoint Behavior
- `POST /upload`
  - Signature: `async def upload_files(files: list[UploadFile] = File(...))`
  - Saves files to disk in `uploads/`
  - Executes parser -> chunker -> embedder -> vector store sequence
  - Persists FAISS index with `save_index()`
  - Returns `UploadResponse`
- `POST /query`
  - Accepts `QueryRequest`
  - Embeds question, searches FAISS, calls `get_answer`
  - Returns `QueryResponse`
  - Returns clear error when index is not yet available

## Coding Conventions
- Every function must have a docstring explaining what it does.
- All function arguments and return types must have type hints.
- API keys must only be loaded from `.env` using `python-dotenv`.
- Never store uploaded files only in memory; always save to disk.
- The embedder model instance must be imported and reused everywhere, never re-instantiated.
- Every chunk must carry metadata: `source_filename` (str) and `page_number` (int).

## Libraries
- fastapi
- uvicorn
- pymupdf
- langchain
- langchain-community
- langchain-text-splitters
- sentence-transformers
- faiss-cpu
- google-genai
- python-dotenv
- pydantic

## Edge Cases That Must Always Be Handled
- PDF is corrupted or has no extractable text.
- User queries something not covered by uploaded documents.
- FAISS index does not exist yet when app starts (first run).
- LLM API call fails or times out.

## What To Never Do
- Never hardcode any API key.
- Never use a different embedding model for ingestion vs query.
- Never let the API layer contain business logic; keep `main.py` thin.
- Never save files only in RAM.
