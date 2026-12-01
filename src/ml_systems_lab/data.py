"""Load the digits dataset without mixing training and held-out data."""

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURE_COUNT = 64
CLASS_COUNT = 10


@dataclass(frozen=True)
class DigitSplits:
    train_x: np.ndarray
    train_y: np.ndarray
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    train_ids: np.ndarray
    val_ids: np.ndarray
    test_ids: np.ndarray
    mean: np.ndarray
    scale: np.ndarray


def load_raw_digits() -> tuple[np.ndarray, np.ndarray]:
    features, labels = load_digits(return_X_y=True)
    return features.astype(np.float32), labels.astype(np.int64)


def load_digit_splits(seed: int = 42) -> DigitSplits:
    features, labels = load_raw_digits()
    indices = np.arange(len(labels))

    train_val_ids, test_ids = train_test_split(
        indices, test_size=0.15, stratify=labels, random_state=seed
    )
    train_ids, val_ids = train_test_split(
        train_val_ids,
        test_size=0.15 / 0.85,
        stratify=labels[train_val_ids],
        random_state=seed,
    )

    # Fit on training samples only. Otherwise the validation/test distribution
    # leaks into the preprocessing step, even when labels stay hidden.
    scaler = StandardScaler().fit(features[train_ids])

    def transform(ids: np.ndarray) -> np.ndarray:
        return scaler.transform(features[ids]).astype(np.float32)

    return DigitSplits(
        train_x=transform(train_ids),
        train_y=labels[train_ids],
        val_x=transform(val_ids),
        val_y=labels[val_ids],
        test_x=transform(test_ids),
        test_y=labels[test_ids],
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
    )


def scale_input(values: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    pixels = np.asarray(values, dtype=np.float32)
    if pixels.ndim == 1:
        pixels = pixels.reshape(1, -1)
    if pixels.ndim != 2 or pixels.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} pixel values per sample")
    if not np.isfinite(pixels).all():
        raise ValueError("Pixel values must be finite numbers")
    if np.any(scale == 0):
        raise ValueError("Invalid scaler: at least one scale is zero")

    return ((pixels - mean) / scale).astype(np.float32)
