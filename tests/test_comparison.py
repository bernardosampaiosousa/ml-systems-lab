import json

import pytest

from ml_systems_lab.comparison import compare_models, write_comparison


def test_comparison_uses_all_four_models(tmp_path):
    report = compare_models(seed=42, epochs=1, iterations=3)
    assert report["train_size"] + report["validation_size"] + report["test_size"] == 1797
    assert report["test_size"] == 270
    assert {row["model"] for row in report["models"]} == {
        "logistic_regression",
        "random_forest",
        "rbf_svm",
        "pytorch_mlp",
    }
    for row in report["models"]:
        for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            assert 0 <= row[metric] <= 1
        assert row["fit_pipeline_seconds"] > 0
        assert [item["batch_size"] for item in row["inference"]] == [1, 64]
        for batch in row["inference"]:
            assert batch["p95_ms"] >= batch["median_ms"] > 0
            assert batch["samples_per_second"] > 0

    path = tmp_path / "comparison.json"
    write_comparison(path, report)
    assert json.loads(path.read_text()) == report
    with pytest.raises(FileExistsError):
        write_comparison(path, report)


@pytest.mark.parametrize("epochs,iterations", [(0, 3), (1, 1)])
def test_invalid_experiment_settings(epochs, iterations):
    with pytest.raises(ValueError):
        compare_models(epochs=epochs, iterations=iterations)
