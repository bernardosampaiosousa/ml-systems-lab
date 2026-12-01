"""The same saved scaler must be used for both training and inference."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .artifacts import LoadedRun
from .data import CLASS_COUNT, load_raw_digits, scale_input
from .model import logits_for


def read_feature_file(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Input JSON must be a list of 64 pixel values")
    return np.asarray(payload, dtype=np.float32)


def example_features(index: int) -> tuple[np.ndarray, int]:
    raw, labels = load_raw_digits()
    if not 0 <= index < len(labels):
        raise ValueError(f"sample index must be between 0 and {len(labels) - 1}")
    return raw[index], int(labels[index])


def predict(run: LoadedRun, features: np.ndarray, top_k: int = 3) -> dict[str, Any]:
    if not 1 <= top_k <= CLASS_COUNT:
        raise ValueError(f"top_k must be between 1 and {CLASS_COUNT}")
    prepared = scale_input(features, run.mean, run.scale)
    if len(prepared) != 1:
        raise ValueError("The CLI predicts one digit at a time")

    # inference_mode skips autograd bookkeeping; this path never trains the model.
    scores = logits_for(run.model, torch.from_numpy(prepared))
    probabilities = torch.softmax(scores, dim=1)[0]
    confidence, class_ids = torch.topk(probabilities, k=top_k)
    return {
        "predicted_digit": int(class_ids[0].item()),
        "confidence": float(confidence[0].item()),
        "top_predictions": [
            {"digit": int(index), "probability": float(prob)}
            for index, prob in zip(class_ids.tolist(), confidence.tolist(), strict=True)
        ],
    }
