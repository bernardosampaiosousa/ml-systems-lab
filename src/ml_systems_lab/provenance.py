"""Identify the dataset, split and environment behind an experiment."""

import hashlib
import os
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .data import DigitSplits, load_raw_digits


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_sha256(features: np.ndarray, labels: np.ndarray) -> str:
    # Fixed byte order and shapes make the digest independent of native array layout.
    digest = hashlib.sha256()
    for array, dtype in ((features, "<f4"), (labels, "<i8")):
        canonical = np.ascontiguousarray(array, dtype=dtype)
        digest.update(str(canonical.shape).encode("ascii"))
        digest.update(canonical.tobytes())
    return digest.hexdigest()


def data_provenance(split: DigitSplits) -> dict:
    features, labels = load_raw_digits()
    return {
        "dataset_sha256": dataset_sha256(features, labels),
        "split_indices": {
            "train": split.train_ids.tolist(),
            "validation": split.val_ids.tolist(),
            "test": split.test_ids.tolist(),
        },
    }


def saved_test_indices(metadata: dict, features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    provenance = metadata["data_provenance"]
    if provenance["dataset_sha256"] != dataset_sha256(features, labels):
        raise ValueError("Saved run belongs to a different dataset")
    partitions = provenance["split_indices"]
    groups = [partitions[name] for name in ("train", "validation", "test")]
    if any(
        not isinstance(group, list) or not group or any(type(i) is not int for i in group)
        for group in groups
    ):
        raise ValueError("Invalid saved split indices")
    combined = [i for group in groups for i in group]
    if sorted(combined) != list(range(len(labels))):
        raise ValueError("Saved split indices must partition the dataset exactly once")
    if [len(group) for group in groups] != [
        metadata["train_size"],
        metadata["val_size"],
        metadata["test_size"],
    ]:
        raise ValueError("Saved split sizes do not match metadata")
    return np.asarray(groups[2], dtype=np.int64)


def experiment_environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        # CI supplies its checkout SHA; local users may explicitly label their source.
        "source_revision": os.getenv("ML_SOURCE_REVISION") or os.getenv("GITHUB_SHA") or None,
        "dependencies": {
            name: version(name)
            for name in (
                "numpy",
                "scipy",
                "scikit-learn",
                "torch",
                "psutil",
                "threadpoolctl",
                "joblib",
            )
        },
    }
