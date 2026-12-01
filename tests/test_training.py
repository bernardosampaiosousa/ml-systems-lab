import pytest

from ml_systems_lab.artifacts import load_run
from ml_systems_lab.inference import example_features, predict
from ml_systems_lab.training import TrainingConfig, evaluate_saved_run, train


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory: pytest.TempPathFactory):
    folder = tmp_path_factory.mktemp("trained") / "run"
    metadata = train(TrainingConfig(output_dir=folder, seed=11, epochs=5, patience=3))
    return folder, metadata


def test_training_saves_evaluable_checkpoint(trained_run) -> None:
    folder, metadata = trained_run
    assert (folder / "model.pt").exists()
    assert (folder / "metadata.json").exists()
    assert 0 <= metadata["test_metrics"]["accuracy"] <= 1
    assert evaluate_saved_run(folder)["accuracy"] == pytest.approx(
        metadata["test_metrics"]["accuracy"]
    )


def test_loaded_inference_probabilities(trained_run) -> None:
    folder, _ = trained_run
    features, _ = example_features(3)
    result = predict(load_run(folder), features, top_k=10)

    assert 0 <= result["predicted_digit"] <= 9
    assert sum(item["probability"] for item in result["top_predictions"]) == pytest.approx(1)


def test_seed_repeats_training_result(tmp_path) -> None:
    first = train(TrainingConfig(tmp_path / "first", seed=19, epochs=3))
    second = train(TrainingConfig(tmp_path / "second", seed=19, epochs=3))

    assert first["history"] == second["history"]
    assert first["test_metrics"] == second["test_metrics"]


def test_existing_run_is_not_overwritten(trained_run) -> None:
    folder, _ = trained_run
    with pytest.raises(FileExistsError):
        train(TrainingConfig(folder, epochs=1))
