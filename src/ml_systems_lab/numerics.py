"""A small stress test for cross-entropy and its gradients."""

import torch
from torch.nn import functional as F


def stable_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy written out so the log-sum-exp trick is visible."""
    if logits.ndim != 2 or targets.shape != (logits.shape[0],):
        raise ValueError("Expected logits [batch, classes] and one target per row")

    # Subtracting the row maximum keeps exp(1000) from overflowing.
    # In the training loop we use torch.nn.CrossEntropyLoss, which already
    # handles this; this version is only for checking the actual math.
    largest = logits.max(dim=1, keepdim=True).values
    log_sum_exp = largest + torch.log(torch.exp(logits - largest).sum(dim=1, keepdim=True))
    correct_class = logits.gather(dim=1, index=targets[:, None])
    return (log_sum_exp - correct_class).mean()


def finite_difference_gradient(
    logits: torch.Tensor, targets: torch.Tensor, epsilon: float = 1e-5
) -> torch.Tensor:
    """Estimate a gradient without autograd, to catch mistakes in the formula."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    gradient = torch.zeros_like(logits)
    for index in range(logits.numel()):
        # Central differences cost two forward passes, but are less biased
        # than a one-sided difference at the same step size.
        above = logits.detach().clone()
        below = logits.detach().clone()
        above.view(-1)[index] += epsilon
        below.view(-1)[index] -= epsilon
        gradient.view(-1)[index] = (
            stable_cross_entropy(above, targets) - stable_cross_entropy(below, targets)
        ) / (2 * epsilon)
    return gradient


def check_numerics() -> dict[str, float | bool]:
    extreme = torch.tensor(
        [[1000.0, 999.0, 997.0], [-1000.0, -999.0, -1002.0]], dtype=torch.float64
    )
    labels = torch.tensor([0, 1])
    stable = stable_cross_entropy(extreme, labels)
    reference = F.cross_entropy(extreme, labels)

    # The deliberately naive path is a regression example: with these logits,
    # direct exp -> sum -> log either overflows or underflows.
    naive = (
        torch.log(torch.exp(extreme).sum(dim=1)) - extreme.gather(1, labels[:, None])[:, 0]
    ).mean()

    small = torch.tensor(
        [[-1.2, 0.3, 2.1], [0.5, -0.4, 1.8]], dtype=torch.float64, requires_grad=True
    )
    analytical = torch.autograd.grad(stable_cross_entropy(small, labels), small)[0]
    estimated = finite_difference_gradient(small, labels)

    return {
        "extreme_logits_stable": bool(torch.isfinite(stable)),
        "naive_logits_finite": bool(torch.isfinite(naive)),
        "reference_loss_absolute_error": float(abs(stable - reference)),
        "finite_difference_max_gradient_error": float((analytical - estimated).abs().max()),
    }
