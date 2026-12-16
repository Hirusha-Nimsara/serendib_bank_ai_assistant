import pytest

from serendib_assistant.retrieval.fusion import reciprocal_rank_fusion


def test_worked_example_from_the_guide():
    bm25 = ["A", "B", "C"]
    dense = ["B", "C", "D"]
    fused = dict(reciprocal_rank_fusion([bm25, dense], k=60))

    assert fused["A"] == pytest.approx(1 / 61)
    assert fused["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["C"] == pytest.approx(1 / 63 + 1 / 62)
    assert fused["D"] == pytest.approx(1 / 63)


def test_chunk_in_both_lists_beats_chunk_in_one():
    fused = reciprocal_rank_fusion([["A", "B", "C"], ["B", "C", "D"]])
    assert [chunk_id for chunk_id, _ in fused] == ["B", "C", "A", "D"]


def test_duplicate_in_one_list_counts_once():
    fused = dict(reciprocal_rank_fusion([["A", "A", "B"]], k=60))
    assert fused["A"] == pytest.approx(1 / 61)
    assert fused["B"] == pytest.approx(1 / 63)


def test_top_n_and_empty_lists():
    assert len(reciprocal_rank_fusion([["A", "B", "C"]], top_n=2)) == 2
    assert reciprocal_rank_fusion([[], []]) == []


def test_k_must_be_positive():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["A"]], k=0)


def test_weights_change_the_order():
    bm25, dense = ["A", "B"], ["B", "A"]
    assert reciprocal_rank_fusion([bm25, dense], weights=[0.9, 0.1])[0][0] == "A"
    assert reciprocal_rank_fusion([bm25, dense], weights=[0.1, 0.9])[0][0] == "B"


def test_equal_weights_match_plain_rrf():
    lists = [["A", "B", "C"], ["C", "A", "E"]]
    plain = [cid for cid, _ in reciprocal_rank_fusion(lists)]
    halves = [cid for cid, _ in reciprocal_rank_fusion(lists, weights=[0.5, 0.5])]
    assert plain == halves


def test_lab5_example_order():
    # Lab 5 cell: rrf([A,B,C,D],[C,A,E,B]) -> A, C, B, E, D
    fused = reciprocal_rank_fusion([["A", "B", "C", "D"], ["C", "A", "E", "B"]])
    assert [cid for cid, _ in fused] == ["A", "C", "B", "E", "D"]


def test_bad_weights_are_rejected():
    with pytest.raises(ValueError, match="one weight"):
        reciprocal_rank_fusion([["A"], ["B"]], weights=[1.0])
    with pytest.raises(ValueError, match="negative"):
        reciprocal_rank_fusion([["A"], ["B"]], weights=[1.0, -1.0])


def test_weight_zero_switches_a_list_off():
    fused = reciprocal_rank_fusion([["A"], ["B"]], weights=[1, 0])
    assert [chunk_id for chunk_id, _ in fused] == ["A"]
