import pytest

from serendib_assistant.retrieval.metrics import (
    context_precision,
    evaluate,
    percentile,
    recall_at_k,
    reciprocal_rank,
)


def test_recall_at_k():
    ranked = ["a", "b", "c", "d", "e", "f"]
    assert recall_at_k(ranked, {"c"}) == 1.0
    assert recall_at_k(ranked, {"f"}) == 0.0  # 6th place is outside the top 5
    assert recall_at_k(ranked, {"a", "f"}) == 0.5
    assert recall_at_k(ranked, {"f"}, k=6) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"b", "c"}) == 0.5
    assert reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0


def test_evaluate_averages_over_questions():
    scores = evaluate([(["a", "b"], {"a"}), (["a", "b"], {"b"}), (["a"], {"z"})])
    assert scores.questions == 3
    assert scores.recall_at_k == pytest.approx(2 / 3)
    assert scores.mrr == pytest.approx((1 + 0.5 + 0) / 3)


def test_bad_input_is_rejected():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set())
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a"}, k=0)
    with pytest.raises(ValueError):
        reciprocal_rank(["a"], set())
    with pytest.raises(ValueError):
        evaluate([])


def test_context_precision_rewards_high_ranks():
    # Same idea as Lab 9: average precision@i at the relevant positions.
    assert context_precision(["a", "b", "c"], {"a", "b"}) == 1.0
    assert context_precision(["x", "a", "y"], {"a"}) == pytest.approx(1 / 2)
    assert context_precision(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    two_hits = context_precision(["a", "x", "b"], {"a", "b"})
    assert two_hits == pytest.approx((1 + 2 / 3) / 2)
    assert context_precision(["x", "y"], {"a"}) == 0.0
    assert context_precision(["x", "x", "x", "x", "x", "a"], {"a"}, k=5) == 0.0


def test_evaluate_reports_precision_and_found_count():
    scores = evaluate([(["a", "b"], {"a"}), (["x", "b"], {"b"}), (["x"], {"z"})])
    assert scores.found == 2
    assert scores.context_precision == pytest.approx((1 + 0.5 + 0) / 3)


def test_percentile_matches_pandas():
    # Same results as pandas Series.median() / quantile(0.95), used in Lab 9.
    values = list(range(1, 101))  # 1..100
    assert percentile(values, 50) == pytest.approx(50.5)
    assert percentile(values, 95) == pytest.approx(95.05)
    assert percentile([1, 3], 50) == 2
    assert percentile([3, 1, 2], 50) == 2
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile([1], 101)
