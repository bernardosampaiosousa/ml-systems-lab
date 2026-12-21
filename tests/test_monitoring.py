from concurrent.futures import ThreadPoolExecutor

import pytest

from ml_systems_lab.monitoring import InferenceSample, PredictionMetrics, latency_summary


def test_empty_metrics_and_nearest_rank_percentiles():
    metrics = PredictionMetrics().snapshot()
    assert metrics["requests_total"] == 0
    assert metrics["mean_confidence"] is None
    assert metrics["request_latency"] == {
        "samples": 0,
        "p50_ms": None,
        "p95_ms": None,
        "p99_ms": None,
    }
    assert latency_summary(tuple(range(1, 101))) == {
        "samples": 100,
        "p50_ms": 50,
        "p95_ms": 95,
        "p99_ms": 99,
    }
    with pytest.raises(ValueError):
        PredictionMetrics(0)


def test_recent_latency_windows_and_lifetime_counters():
    metrics = PredictionMetrics(window_size=2)
    metrics.record(200, 1.0, InferenceSample(0.5, 3, 0.8))
    metrics.record(422, 2.0)
    metrics.record(200, 3.0, InferenceSample(1.5, 7, 0.6))
    metrics.record(500, 4.0)
    metrics.record(200, 5.0, InferenceSample(2.5, 3, 0.4))
    result = metrics.snapshot()

    assert result["requests_total"] == 5
    assert result["requests_by_outcome"] == {
        "success": 3,
        "client_error": 1,
        "server_error": 1,
        "other": 0,
    }
    assert result["request_latency"] == {
        "samples": 2,
        "p50_ms": 4.0,
        "p95_ms": 5.0,
        "p99_ms": 5.0,
    }
    assert result["inference_latency"]["p50_ms"] == 1.5
    assert result["inference_latency"]["p99_ms"] == 2.5
    assert result["predictions_total"] == 3
    assert result["predicted_digits"] == [0, 0, 0, 2, 0, 0, 0, 1, 0, 0]
    assert result["mean_confidence"] == pytest.approx(0.6)


def test_concurrent_updates_are_not_lost():
    metrics = PredictionMetrics(window_size=32)

    def record(_):
        metrics.record(200, 2.0, InferenceSample(1.0, 4, 0.5))
        metrics.record(422, 1.0)
        snapshot = metrics.snapshot()
        assert sum(snapshot["predicted_digits"]) == snapshot["predictions_total"]
        assert sum(snapshot["requests_by_outcome"].values()) == snapshot["requests_total"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(record, range(200)))

    result = metrics.snapshot()
    assert result["requests_total"] == 400
    assert result["predictions_total"] == 200
    assert result["predicted_digits"][4] == 200
    assert result["request_latency"]["samples"] == 32
    assert result["inference_latency"]["samples"] == 32
