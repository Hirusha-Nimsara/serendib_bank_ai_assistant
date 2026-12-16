from pathlib import Path

import pytest

from serendib_assistant.retrieval.bm25 import STOPWORDS, BM25Index, tokenize
from serendib_assistant.retrieval.chunks import load_chunks

SAMPLE = Path(__file__).parent / "fixtures" / "sample_chunks.jsonl"


@pytest.fixture(scope="module")
def index():
    return BM25Index(load_chunks(SAMPLE))


def test_tokenize_keeps_numbers_whole():
    assert tokenize("Fee: LKR 1,000 at 5.5%!") == ["fee", "lkr", "1000", "at", "5.5"]


def test_number_with_or_without_comma_matches():
    assert tokenize("LKR 1,500") == tokenize("LKR 1500") == ["lkr", "1500"]
    assert tokenize("1,500.75") == ["1500.75"]


def test_question_without_comma_finds_number_with_comma(index):
    # The chunk says "LKR 1,500"; the question writes 1500.
    assert index.search("late payment fee 1500")[0][0] == "sbs-tariff-004"


def test_exact_words_find_the_right_chunk(index):
    hits = index.search("premature withdrawal fee fixed deposit")
    assert hits[0][0] == "sbn-tariff-005"


def test_number_in_question_helps(index):
    hits = index.search("which card has a late payment fee of LKR 1,500")
    assert hits[0][0] == "sbs-tariff-004"


def test_results_are_best_first_and_limited(index):
    hits = index.search("credit card fee", top_k=3)
    assert len(hits) == 3
    scores = [score for _, score in hits]
    assert scores == sorted(scores, reverse=True)


def test_allowed_ids_limit_the_results(index):
    allowed = {"sbs-tariff-001", "sbs-tariff-002"}
    hits = index.search("minimum balance savings account", allowed_ids=allowed)
    assert {chunk_id for chunk_id, _ in hits} <= allowed
    assert hits[0][0] == "sbs-tariff-001"


def test_no_matching_words_gives_no_results(index):
    assert index.search("zebra giraffe") == []
    assert index.search("   ") == []
    assert index.search("fee", top_k=0) == []


def test_empty_chunk_list_is_an_error():
    with pytest.raises(ValueError):
        BM25Index([])


def test_stopwords_can_be_removed():
    assert tokenize("What is the fee", remove_stopwords=True) == ["fee"]
    assert "the" in STOPWORDS and "fee" not in STOPWORDS


def test_stopword_index_still_finds_the_chunk():
    index = BM25Index(load_chunks(SAMPLE), remove_stopwords=True)
    hits = index.search("what is the premature withdrawal fee")
    assert hits[0][0] == "sbn-tariff-005"
    assert index.search("what is the") == []  # only stopwords left: nothing to search
