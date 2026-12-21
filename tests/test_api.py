import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml_systems_lab.api import create_app
from ml_systems_lab.artifacts import load_run, save_run
from ml_systems_lab.inference import predict
from ml_systems_lab.model import build_model


@pytest.fixture
def checkpoint(tmp_path):
    # A real weights/scaler round-trip without training in every API test.
    save_run(
        tmp_path,
        build_model(),
        {"preprocessing": {"mean": [0.0] * 64, "scale": [1.0] * 64}},
    )
    return tmp_path


def test_http_prediction_matches_direct_inference(checkpoint):
    values = [float(i % 17) for i in range(64)]
    expected = predict(load_run(checkpoint), np.asarray(values, dtype=np.float32))
    with TestClient(create_app(checkpoint)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post("/predict", json={"pixels": values})
        assert response.status_code == 200
        actual = response.json()
        assert actual["predicted_digit"] == expected["predicted_digit"]
        assert actual["confidence"] == pytest.approx(expected["confidence"], abs=1e-6)
        assert len(actual["top_predictions"]) == 3
        for item, reference in zip(
            actual["top_predictions"], expected["top_predictions"], strict=True
        ):
            assert item["digit"] == reference["digit"]
            assert item["probability"] == pytest.approx(reference["probability"], abs=1e-6)
        assert client.get("/").status_code == 200
        assert client.get("/assets/app.js").status_code == 200
        assert client.get("/assets/style.css").status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"pixels": [0] * 63},
        {"pixels": [0] * 63 + [17]},
        {"pixels": [0] * 63 + [-1]},
        {"pixels": [0] * 63 + ["4"]},
        {"pixels": [0] * 64, "top_k": 11},
    ],
)
def test_invalid_inputs(checkpoint, body):
    with TestClient(create_app(checkpoint)) as client:
        assert client.post("/predict", json=body).status_code == 422


def test_missing_checkpoint_fails_startup(tmp_path):
    with pytest.raises(FileNotFoundError), TestClient(create_app(tmp_path)):
        pass


def test_metrics_count_predictions_rejections_and_failures(checkpoint, monkeypatch):
    with TestClient(create_app(checkpoint), raise_server_exceptions=False) as client:
        empty = client.get("/metrics").json()
        assert empty["requests_total"] == 0
        assert len(empty["checkpoint_sha256"]) == 64
        assert empty["inference_latency"]["p95_ms"] is None

        result = client.post("/predict", json={"pixels": [0] * 64}).json()
        assert client.post("/predict", json={"pixels": [0] * 63}).status_code == 422

        def broken(*args):
            raise RuntimeError("simulated inference error")

        monkeypatch.setattr("ml_systems_lab.api.predict", broken)
        assert client.post("/predict", json={"pixels": [0] * 64}).status_code == 500
        assert client.get("/health").status_code == 200
        stats = client.get("/metrics").json()

        assert stats["requests_total"] == 3
        assert stats["requests_by_outcome"] == {
            "success": 1,
            "client_error": 1,
            "server_error": 1,
            "other": 0,
        }
        assert stats["predictions_total"] == 1
        assert stats["predicted_digits"][result["predicted_digit"]] == 1
        assert stats["mean_confidence"] == pytest.approx(result["confidence"])
        assert stats["request_latency"]["samples"] == 3
        assert stats["inference_latency"]["samples"] == 1
        assert stats["request_latency"]["p99_ms"] >= stats["inference_latency"]["p99_ms"] >= 0


def test_metrics_reset_with_new_service_lifespan(checkpoint):
    app = create_app(checkpoint)
    with TestClient(app) as client:
        assert client.post("/predict", json={"pixels": [0] * 64}).status_code == 200
        assert client.get("/metrics").json()["requests_total"] == 1
    with TestClient(app) as client:
        assert client.get("/metrics").json()["requests_total"] == 0
