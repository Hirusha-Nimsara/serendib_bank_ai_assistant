
"""Tests for bank and product grounding checks."""

from serendib_assistant.grounding import (
    bank_patterns,
    is_complaint_query,
    passage_text,
    unsupported_topic,
)


def test_answer_about_another_product_or_bank_is_refused():
    card_text = [
        "Credit card interest rate is 28% per annum.",
    ]

    assert (
        unsupported_topic(
            "What is the Serendib Bank personal loan rate?",
            card_text,
        )
        == "loan"
    )

    assert (
        unsupported_topic(
            "What is the DFCC savings rate?",
            card_text,
        )
        == "savings"
    )

    assert (
        unsupported_topic(
            "What is the Commercial Bank credit card PIN fee?",
            card_text,
        )
        == "Commercial Bank"
    )


def test_supported_product_and_bank_are_not_refused():
    evidence = [
        "People's Bank credit card late payment fee is Rs. 500.",
    ]

    assert (
        unsupported_topic(
            "What is the People's Bank credit card late fee?",
            evidence,
        )
        is None
    )


def test_serendib_alone_is_not_a_bank_name():
    assert unsupported_topic(
        "Hi Serendib!",
        [],
    ) is None


def test_product_synonyms():
    evidence = [
        "Personal loans and cash advances are available.",
        "Gold loans and term deposits are offered.",
    ]

    assert unsupported_topic("What are the loan rates?", evidence) is None
    assert unsupported_topic("What are the advance rates?", evidence) is None
    assert unsupported_topic("What is the gold loan rate?", evidence) is None
    assert unsupported_topic("What is the fixed deposit rate?", evidence) is None

    assert unsupported_topic("I am saving money.", []) is None


def test_bank_is_checked_in_all_passages_and_product_in_cited_ones():
    question = (
        "What is the People's Bank credit card late fee "
        "under CBSL rules?"
    )

    cited_passages = [
        "CBSL credit card guidelines explain late payment rules.",
    ]

    all_retrieved_passages = [
        *cited_passages,
        "People's Bank credit card tariff and late payment charges.",
    ]

    assert (
        unsupported_topic(
            question,
            cited_passages,
            bank_texts=all_retrieved_passages,
        )
        is None
    )

    assert (
        unsupported_topic(
            question,
            cited_passages,
        )
        == "People's Bank"
    )


def test_banks_are_added_from_document_institutions():
    banks = bank_patterns(
        ["People's Bank", "Sample Bank North"]
    )

    assert "Sample Bank North" in banks
    assert "People's Bank" in banks

    assert (
        unsupported_topic(
            "What are Sample Bank North savings rates?",
            ["Sample Bank North savings account tariff."],
            banks=banks,
        )
        is None
    )


def test_complaint_queries_are_detected():
    assert is_complaint_query("I want to make a complaint.")
    assert is_complaint_query("I am complaining about a card charge.")
    assert not is_complaint_query("What are the credit card fees?")


def test_passage_text_includes_retrieval_metadata():
    passage = {
        "title": "Credit Card Tariff",
        "publisher": "Serendib Bank",
        "institution": "Serendib Bank",
        "section": "Card Fees",
        "text": "PIN replacement fee is Rs. 200.",
    }

    result = passage_text(passage)

    assert "Credit Card Tariff" in result
    assert "Serendib Bank" in result
    assert "Card Fees" in result
    assert "PIN replacement fee is Rs. 200." in result
