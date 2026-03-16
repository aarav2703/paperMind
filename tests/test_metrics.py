from papermind.evaluation.generation_metrics import citation_grounding_precision, hallucination_rate
from papermind.evaluation.retrieval_metrics import mrr, ndcg_at_k, recall_at_k


def test_recall_at_k() -> None:
    assert recall_at_k({"a", "b"}, ["b", "c"], 1) == 0.5


def test_mrr() -> None:
    assert mrr({"x"}, ["a", "x", "b"]) == 0.5


def test_ndcg_at_k() -> None:
    assert ndcg_at_k({"x"}, ["x", "y"], 1) == 1.0


def test_generation_metrics() -> None:
    assert citation_grounding_precision(["a", "b"], {"a"}) == 0.5
    assert hallucination_rate(4, 1) == 0.25
