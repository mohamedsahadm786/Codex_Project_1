"""Simple manual test for LLM prompt + Gemini API flow."""

from llm import get_answer


def run_test() -> None:
    """Call get_answer with fake trade-law chunks and print the response."""
    fake_chunks = [
        {
            "text": (
                "Under the Trade Facilitation and Trade Enforcement Act, importers must "
                "exercise reasonable care in classifying goods and maintaining documentation "
                "for customs valuation."
            ),
            "source_filename": "us_trade_compliance_guide.pdf",
            "page_number": 12,
        },
        {
            "text": (
                "Section 301 tariffs authorize additional duties on certain imported goods "
                "from designated countries. Duty rates and product exclusions are published "
                "through official notices and can change over time."
            ),
            "source_filename": "tariff_actions_reference.pdf",
            "page_number": 7,
        },
        {
            "text": (
                "For anti-dumping and countervailing duty matters, importers may face retroactive "
                "liability after administrative review. Companies should monitor liquidation "
                "instructions and preserve entry records."
            ),
            "source_filename": "trade_remedies_handbook.pdf",
            "page_number": 21,
        },
    ]

    question = "What are key compliance risks for companies importing goods under U.S. trade laws?"
    result = get_answer(question=question, retrieved_chunks=fake_chunks)

    print("Answer:")
    print(result["answer"])
    print("\nCitations:")
    for citation in result["citations"]:
        print(f"- {citation}")


if __name__ == "__main__":
    run_test()
