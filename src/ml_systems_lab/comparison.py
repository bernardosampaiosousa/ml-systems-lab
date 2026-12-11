"""Compare fixed classifiers on the same held-out digits split."""

import json
import platform
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import sklearn
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from .artifacts import load_run
from .data import load_digit_splits
from .model import logits_for
from .provenance import data_provenance, experiment_environment
from .training import TrainingConfig, train


def _measure(predict, batch: np.ndarray, warmup: int, iterations: int) -> dict:
    for _ in range(warmup):
        predict(batch)

    elapsed = []
    for _ in range(iterations):
        started = perf_counter()
        predict(batch)
        elapsed.append(perf_counter() - started)

    return {
        "batch_size": len(batch),
        "median_ms": statistics.median(elapsed) * 1000,
        "p95_ms": float(np.percentile(elapsed, 95)) * 1000,
        "samples_per_second": len(batch) * iterations / sum(elapsed),
    }


def _result(name, predict, split, fit_seconds, iterations) -> dict:
    predicted = predict(split.test_x)
    return {
        "model": name,
        "fit_pipeline_seconds": fit_seconds,
        "accuracy": float(accuracy_score(split.test_y, predicted)),
        "macro_precision": float(
            precision_score(split.test_y, predicted, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(split.test_y, predicted, average="macro", zero_division=0)
        ),
        "macro_f1": float(f1_score(split.test_y, predicted, average="macro", zero_division=0)),
        "inference": [
            _measure(predict, split.test_x[:size], warmup=10, iterations=iterations)
            for size in (1, 64)
        ],
    }


def compare_models(seed: int = 42, epochs: int = 30, iterations: int = 100) -> dict:
    if epochs < 1 or iterations < 2:
        raise ValueError("epochs must be positive and iterations must be >= 2")

    split = load_digit_splits(seed)
    # Keep these configurations fixed before inspecting the held-out results.
    estimators = [
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=seed)),
        (
            "random_forest",
            RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1),
        ),
        ("rbf_svm", SVC(C=1.0, kernel="rbf", gamma="scale")),
    ]
    results = []
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1), TemporaryDirectory() as folder:
            for name, estimator in estimators:
                started = perf_counter()
                estimator.fit(split.train_x, split.train_y)
                fit_seconds = perf_counter() - started
                results.append(_result(name, estimator.predict, split, fit_seconds, iterations))

            # Reuse the existing validation-selected training pipeline rather than a second MLP.
            run_dir = Path(folder) / "mlp"
            started = perf_counter()
            train(TrainingConfig(output_dir=run_dir, seed=seed, epochs=epochs))
            fit_seconds = perf_counter() - started
            model = load_run(run_dir).model

            def predict_mlp(batch):
                return logits_for(model, torch.from_numpy(batch)).argmax(dim=1).numpy()

            results.append(_result("pytorch_mlp", predict_mlp, split, fit_seconds, iterations))
    finally:
        torch.set_num_threads(previous_threads)

    return {
        "dataset": "scikit-learn digits",
        "seed": seed,
        "train_size": len(split.train_y),
        "validation_size": len(split.val_y),
        "test_size": len(split.test_y),
        "mlp_max_epochs": epochs,
        "warmup": 10,
        "iterations": iterations,
        "cpu_threads": 1,
        "data_provenance": data_provenance(split),
        "environment": {
            **experiment_environment(),
            "python": platform.python_version(),
            "machine": platform.machine(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "models": results,
    }


def write_comparison(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep older experimental results intact.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
