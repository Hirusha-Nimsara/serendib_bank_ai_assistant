from pathlib import Path

import pytest

from serendib_assistant.retrieval.chunks import load_chunks
from serendib_assistant.retrieval.filters import SearchFilter

SAMPLE = Path(__file__).parent / "fixtures" / "sample_chunks.jsonl"
CHUNKS = load_chunks(SAMPLE)


def test_empty_filter_allows_everything():
    search_filter = SearchFilter()
    assert search_filter.is_empty()
    assert search_filter.allowed_ids(CHUNKS) is None


def test_institution_filter_ignores_case():
    allowed = SearchFilter(institution="sample bank south").allowed_ids(CHUNKS)
    assert allowed
    assert all(cid.startswith("sbs-") for cid in allowed)


def test_category_filter():
    allowed = SearchFilter(category="credit_card").allowed_ids(CHUNKS)
    assert allowed == {"sbn-tariff-006", "sbn-tariff-007", "sbs-tariff-004",
                       "sbs-tariff-005"}


def test_date_range_leaves_out_the_old_schedule():
    allowed = SearchFilter(effective_from="2025-01-01").allowed_ids(CHUNKS)
    assert "sbs-old-001" not in allowed
    assert "sbs-tariff-001" in allowed


def test_filters_combine():
    search_filter = SearchFilter(institution="Sample Bank South", category="savings",
                                 effective_to="2024-12-31")
    assert search_filter.allowed_ids(CHUNKS) == {"sbs-old-001"}


def test_no_match_gives_an_empty_set_not_none():
    assert SearchFilter(institution="Unknown Bank").allowed_ids(CHUNKS) == set()


def test_bad_dates_are_rejected():
    with pytest.raises(ValueError, match="effective_from"):
        SearchFilter(effective_from="2026/01/01")
    with pytest.raises(ValueError, match="effective_to"):
        SearchFilter(effective_to="20261231")
    with pytest.raises(ValueError, match="after"):
        SearchFilter(effective_from="2026-06-01", effective_to="2026-01-01")
