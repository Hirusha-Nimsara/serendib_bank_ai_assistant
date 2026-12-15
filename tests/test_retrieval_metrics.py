import pytest

from serendib_assistant.retrieval.metrics import evaluate, recall_at_k, reciprocal_rank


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
