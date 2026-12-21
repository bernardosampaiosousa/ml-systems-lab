"""Bounded, process-local measurements for the prediction endpoint."""

from collections import deque
from dataclasses import dataclass
from math import ceil
from threading import Lock


@dataclass(frozen=True)
class InferenceSample:
    duration_ms: float
    digit: int
    confidence: float


def latency_summary(samples: tuple[float, ...]) -> dict:
    if not samples:
        return {"samples": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None}
    ordered = sorted(samples)

    def percentile(q: float) -> float:
        return ordered[ceil(q * len(ordered)) - 1]

    return {
        "samples": len(ordered),
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
    }


class PredictionMetrics:
    def __init__(self, window_size: int = 1024):
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self._lock = Lock()
        self._window_size = window_size
        self._requests = {"success": 0, "client_error": 0, "server_error": 0, "other": 0}
        self._request_ms: deque[float] = deque(maxlen=window_size)
        self._inference_ms: deque[float] = deque(maxlen=window_size)
        self._digits = [0] * 10
        self._confidence_sum = 0.0
        self._predictions = 0

    def record(
        self, status: int, duration_ms: float, sample: InferenceSample | None = None
    ) -> None:
        if 200 <= status < 300:
            outcome = "success"
        elif 400 <= status < 500:
            outcome = "client_error"
        elif 500 <= status < 600:
            outcome = "server_error"
        else:
            outcome = "other"

        with self._lock:
            self._requests[outcome] += 1
            self._request_ms.append(duration_ms)
            if outcome == "success" and sample is not None:
                self._inference_ms.append(sample.duration_ms)
                self._digits[sample.digit] += 1
                self._confidence_sum += sample.confidence
                self._predictions += 1

    def snapshot(self) -> dict:
        # Copy under the lock; percentile sorting need not block inference workers.
        with self._lock:
            requests = self._requests.copy()
            request_ms = tuple(self._request_ms)
            inference_ms = tuple(self._inference_ms)
            digits = self._digits.copy()
            predictions = self._predictions
            confidence = self._confidence_sum

        return {
            "requests_total": sum(requests.values()),
            "requests_by_outcome": requests,
            "window_size": self._window_size,
            "request_latency": latency_summary(request_ms),
            "inference_latency": latency_summary(inference_ms),
            "predictions_total": predictions,
            "predicted_digits": digits,
            "mean_confidence": confidence / predictions if predictions else None,
        }
