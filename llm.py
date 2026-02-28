"""Prompt construction and Gemini answer generation utilities."""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()


def build_prompt(question: str, retrieved_chunks: list[dict[str, int | str]]) -> str:
    """Build a grounded prompt that constrains answers to retrieved document context.

    Args:
        question: User question to answer.
        retrieved_chunks: Retrieved context chunks containing `text`,
            `source_filename`, and `page_number`.

    Returns:
        A formatted prompt string for Gemini.
    """
    if not retrieved_chunks:
        context_text = "No context chunks were retrieved."
    else:
        context_blocks: list[str] = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            source_filename = str(chunk["source_filename"])
            page_number = int(chunk["page_number"])
            text = str(chunk["text"])
            context_blocks.append(
                f"[CHUNK {idx}]\n"
                f"source_filename: {source_filename}\n"
                f"page_number: {page_number}\n"
                f"text:\n{text}"
            )
        context_text = "\n\n".join(context_blocks)

    return (
        "You are a document QA assistant.\n"
        "Answer ONLY using the provided context chunks.\n"
        "If the context is insufficient, respond exactly with:\n"
        "\"I could not find relevant information in the uploaded documents\"\n\n"
        "When you provide facts, cite source filename and page number for each point.\n"
        "Return your output as strict JSON with this exact schema:\n"
        "{\n"
        '  "answer": "string",\n'
        '  "citations": ["source_filename (page X)", "..."]\n'
        "}\n\n"
        f"Question:\n{question}\n\n"
        f"Context:\n{context_text}"
    )


def get_answer(
    question: str, retrieved_chunks: list[dict[str, int | str]]
) -> dict[str, str | list[str]]:
    """Generate an answer from Gemini using retrieved chunks and return answer plus citations.

    Args:
        question: User question to answer.
        retrieved_chunks: Retrieved context chunks containing `text`,
            `source_filename`, and `page_number`.

    Returns:
        A dictionary with:
        - answer: Generated answer text.
        - citations: List of citation strings.

    Raises:
        ValueError: If the Gemini API key is missing.
        RuntimeError: If the Gemini API call fails.
    """
    if not retrieved_chunks:
        return {
            "answer": "I could not find relevant information in the uploaded documents",
            "citations": [],
        }

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in the environment or .env file.")

    client = genai.Client(api_key=api_key)
    prompt = build_prompt(question=question, retrieved_chunks=retrieved_chunks)

    try:
        response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        response_text = (response.text or "").strip()
    except Exception as exc:
        raise RuntimeError(f"Gemini API call failed: {exc}") from exc

    try:
        parsed = json.loads(response_text)
        answer = str(parsed.get("answer", "")).strip()
        citations_raw = parsed.get("citations", [])
        citations = [str(item) for item in citations_raw] if isinstance(citations_raw, list) else []
        if not answer:
            answer = "I could not find relevant information in the uploaded documents"
        return {"answer": answer, "citations": citations}
    except json.JSONDecodeError:
        fallback_citations = [
            f"{chunk['source_filename']} (page {chunk['page_number']})" for chunk in retrieved_chunks
        ]
        return {"answer": response_text, "citations": fallback_citations}
