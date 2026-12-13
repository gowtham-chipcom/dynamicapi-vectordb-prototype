import pytest

from scripts.evaluate_retrieval import calculate_metrics, percentile_95


def test_metrics_calculate_recall_and_mrr_with_hit_and_miss():
    queries = [
        {"query_id": "Q1", "expected_intent_id": "A"},
        {"query_id": "Q2", "expected_intent_id": "B"},
        {"query_id": "Q3", "expected_intent_id": "C"},
    ]
    results = [
        [{"intent_id": "A"}, {"intent_id": "X"}],
        [{"intent_id": "X"}, {"intent_id": "B"}],
        [{"intent_id": "X"}, {"intent_id": "Y"}],
    ]
    metrics = calculate_metrics(queries, results)
    assert metrics["recall@1"] == pytest.approx(1 / 3)
    assert metrics["recall@3"] == pytest.approx(2 / 3)
    assert metrics["recall@5"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)
    assert len(metrics["misses"]) == 1
    assert metrics["misses"][0]["query_id"] == "Q3"


def test_metrics_return_zero_for_empty_results():
    queries = [{"query_id": "Q1", "expected_intent_id": "A"}]
    metrics = calculate_metrics(queries, [[]])
    assert metrics["recall@1"] == 0
    assert metrics["mrr"] == 0
    assert len(metrics["misses"]) == 1


def test_percentile_95_returns_float():
    assert percentile_95([1.0, 2.0, 3.0, 4.0, 5.0]) == pytest.approx(4.8)


def test_metrics_reject_query_result_count_mismatch():
    with pytest.raises(ValueError, match="count mismatch"):
        calculate_metrics([{"expected_intent_id": "A"}], [])


def test_metrics_reject_empty_query_set():
    with pytest.raises(ValueError, match="empty query set"):
        calculate_metrics([], [])


def test_p95_rejects_empty_latency_sample():
    with pytest.raises(ValueError, match="empty latency sample"):
        percentile_95([])
