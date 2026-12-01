import numpy as np
import pytest

from ml_systems_lab.data import load_digit_splits, load_raw_digits, scale_input


def test_split_has_no_shared_samples() -> None:
    split = load_digit_splits(seed=42)
    train, val, test = map(set, (split.train_ids, split.val_ids, split.test_ids))

    assert not (train & val or train & test or val & test)
    assert len(train | val | test) == len(load_raw_digits()[1])


def test_scaler_uses_training_data_only() -> None:
    split = load_digit_splits(seed=42)
    raw, _ = load_raw_digits()

    np.testing.assert_allclose(split.mean, raw[split.train_ids].mean(axis=0), atol=1e-5)
    assert split.train_x.shape[1] == 64
    assert split.test_x.shape[1] == 64


@pytest.mark.parametrize("invalid", [[1, 2, 3], [float("nan")] * 64])
def test_inference_rejects_invalid_input(invalid: list[float]) -> None:
    with pytest.raises(ValueError):
        scale_input(np.asarray(invalid), np.zeros(64), np.ones(64))
