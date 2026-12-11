import json

import numpy as np
import pytest

from ml_systems_lab.artifacts import load_run
from ml_systems_lab.data import load_digit_splits, load_raw_digits
from ml_systems_lab.provenance import data_provenance, dataset_sha256, saved_test_indices
from ml_systems_lab.training import TrainingConfig, evaluate_saved_run, train


def test_dataset_digest_changes_with_features_or_labels():
    features, labels = load_raw_digits()
    original = dataset_sha256(features, labels)
    assert dataset_sha256(np.asfortranarray(features), labels) == original
    changed = features.copy()
    changed[0, 0] += 1
    assert dataset_sha256(changed, labels) != original
    changed_labels = labels.copy()
    changed_labels[0] = (changed_labels[0] + 1) % 10
    assert dataset_sha256(features, changed_labels) != original


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("ML_SOURCE_REVISION", "test-revision")
    folder = tmp_path / "run"
    metadata = train(TrainingConfig(folder, epochs=1))
    return folder, metadata


def test_saved_split_and_environment(run, monkeypatch):
    folder, metadata = run
    assert metadata["environment"]["source_revision"] == "test-revision"
    assert metadata["environment"]["dependencies"]["torch"]
    assert metadata["data_provenance"] == data_provenance(load_digit_splits(42))

    def unexpected_split(_seed):
        raise AssertionError("Evaluation should use saved indices")

    monkeypatch.setattr("ml_systems_lab.training.load_digit_splits", unexpected_split)
    assert evaluate_saved_run(folder)["accuracy"] == pytest.approx(
        metadata["test_metrics"]["accuracy"]
    )


def test_checkpoint_checksum_detects_changed_weights(run):
    folder, metadata = run
    assert len(metadata["weights_sha256"]) == 64
    path = folder / "model.pt"
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_run(folder)


def test_legacy_metadata_still_loads_and_evaluates(run):
    folder, metadata = run
    metadata.pop("weights_sha256")
    metadata.pop("data_provenance")
    (folder / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    assert evaluate_saved_run(folder)["accuracy"] == pytest.approx(
        metadata["test_metrics"]["accuracy"]
    )


def test_wrong_dataset_and_overlapping_split_are_rejected(run):
    _, metadata = run
    features, labels = load_raw_digits()
    provenance = metadata["data_provenance"]
    original = provenance["dataset_sha256"]
    provenance["dataset_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="different dataset"):
        saved_test_indices(metadata, features, labels)
    provenance["dataset_sha256"] = original
    provenance["split_indices"]["test"][0] = provenance["split_indices"]["train"][0]
    with pytest.raises(ValueError, match="partition"):
        saved_test_indices(metadata, features, labels)
