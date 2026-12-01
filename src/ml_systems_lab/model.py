"""The model is deliberately small enough to train on a laptop CPU."""

import torch
from torch import nn

from .data import CLASS_COUNT, FEATURE_COUNT


def build_model() -> nn.Module:
    # The 8x8 images are tiny. A two-hidden-layer MLP is enough to get a
    # useful baseline while keeping CPU inference and profiling simple.
    return nn.Sequential(
        nn.Linear(FEATURE_COUNT, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, CLASS_COUNT),
    )


@torch.inference_mode()
def logits_for(model: nn.Module, features: torch.Tensor) -> torch.Tensor:
    model.eval()
    return model(features)
