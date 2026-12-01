import pytest
import torch

from ml_systems_lab.numerics import check_numerics, finite_difference_gradient, stable_cross_entropy


def test_extreme_logits_stay_finite_and_match_torch() -> None:
    result = check_numerics()
    assert result["extreme_logits_stable"] is True
    assert result["naive_logits_finite"] is False
    assert result["reference_loss_absolute_error"] < 1e-10
    assert result["finite_difference_max_gradient_error"] < 1e-7


def test_numerical_helpers_reject_bad_shapes_and_step() -> None:
    logits = torch.zeros(2, 3)
    targets = torch.tensor([1, 0])
    with pytest.raises(ValueError):
        stable_cross_entropy(logits, torch.tensor([1]))
    with pytest.raises(ValueError):
        finite_difference_gradient(logits, targets, epsilon=0)
